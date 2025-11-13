import torch
from torch import nn
import torch.nn.functional as F
from itertools import product
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding


class GNNPreProcessor(BaseModel):
    def __init__(self, 
                 feature_map, 
                 model_id="GNNPreProcessor", 
                 gpu=-1, 
                 learning_rate=1e-3, 
                 embedding_dim=10, 
                 gnn_layers=3,
                 use_residual=True,
                 use_gru=True,
                 reuse_graph_layer=False,
                 embedding_regularizer=None,
                 net_regularizer=None,
                 **kwargs):
        super(GNNPreProcessor, self).__init__(feature_map, 
                                    model_id=model_id, 
                                    gpu=gpu, 
                                    embedding_regularizer=embedding_regularizer,
                                    net_regularizer=net_regularizer,
                                    **kwargs)
        num_fields = feature_map.num_fields
        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        self.fignn = FiGNN_Layer(num_fields, 
                                 embedding_dim,
                                 gnn_layers=gnn_layers,
                                 reuse_graph_layer=reuse_graph_layer,
                                 use_gru=use_gru,
                                 use_residual=use_residual)
        self.fc = AttentionalPrediction(num_fields, embedding_dim)
        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        self.model_to_device()
        # --- GNN-LRP ---
        self._enable_cache = False
        self._cache = {}
                    
    def forward(self, inputs):
        X = self.get_inputs(inputs)
        feature_emb = self.embedding_layer(X)
        if self._enable_cache:
            self._cache.clear()
            self._cache["feature_emb"] = feature_emb
            self.fignn.enable_cache(True)
            self.fc.enable_cache(True)
        else:
            self.fignn.enable_cache(False)
            self.fc.enable_cache(False)

        h_out = self.fignn(feature_emb)
        y_pred = self.fc(h_out)
        y_pred = self.output_activation(y_pred)
        return_dict = {"y_pred": y_pred}
        return return_dict

    # ---------------- GNN-LRP ----------------  #
    def enable_lrp(self, enabled: bool = True):
        self._enable_cache = enabled

    def _gather_cache(self):
        if not self._enable_cache:
            return None
        self._cache.update(self.fignn.get_cache())
        self._cache.update(self.fc.get_cache())
        return self._cache

    @torch.no_grad()
    def explain(self, inputs, target_logit: torch.Tensor = None, eps: float = 1e-12, gamma: float = 3.0):
        """
        Batch: dict
        返回:
          field_importance: (N, F)
          pair_importance:  (N, F, F)
        """
        if hasattr(inputs, "__iter__") and not isinstance(inputs, dict):
            all_field, all_pair, all_triple = [], [], []
            for batch in inputs:
                res = self._explain_single_batch(batch, target_logit=target_logit, eps=eps, gamma=gamma)
                all_field.append(res["field_importance"])  # (B,F)
                all_pair.append(res["pair_importance"])    # (B,F,F)
                if "triple_importance" in res:
                    all_triple.append(res["triple_importance"])  # (B,F,F,F)
            ret = {
                "field_importance": torch.cat(all_field, dim=0),
                "pair_importance": torch.cat(all_pair, dim=0)
            }
            if len(all_triple) > 0:
                ret["triple_importance"] = torch.cat(all_triple, dim=0)
            return ret
        return self._explain_single_batch(inputs, target_logit=target_logit, eps=eps, gamma=gamma)

    def _explain_single_batch(self, batch_inputs, target_logit: torch.Tensor = None, eps: float = 1e-12, gamma: float = 0.2):
        self.enable_lrp(True)
        out = self.forward(batch_inputs)
        cache = self._gather_cache()
        h_final = cache["h_out_list"][-1]  # (B, F, D)
        score = cache["score"]            # (B, F)
        weight = cache["weight"]          # (B, F)

        B, F, D = h_final.shape

        # 1) 从输出到字段打分：y = sum_f weight_f * score_f
        if target_logit is None:
            target_logit = (weight * score).sum(dim=1, keepdim=True)  # (B,1)

        # 贡献分配
        z_pos = torch.relu(weight) * torch.relu(score) + gamma * eps  # (B, F)
        z_norm = z_pos.sum(dim=1, keepdim=True) + eps
        R_field_score = target_logit * (z_pos / z_norm)  # (B, F)

        # 2) 字段打分回传到 h
        w1 = self.fc.mlp1.weight  # (1, D)
        w1_pos = torch.relu(w1)
        h_pos = torch.relu(h_final)
        contrib = h_pos * w1_pos  # (B, F, D)
        denom = contrib.sum(dim=2, keepdim=True) + eps
        R_h = contrib / denom * R_field_score.unsqueeze(-1)  # (B, F, D)

        # 3) 逐层回传到输入并累计边重要度
        pair_importance = torch.zeros(B, F, F, device=h_final.device)
        R_node_scalar = R_h.sum(dim=2)  # (B, F)
        T_list = []

        # 反向遍历 GNN 层
        L = len(cache.get("g_list", []))
        for l in reversed(range(L)):
            g = cache["g_list"][l]            # (B, F, F)
            h_in = cache["h_in_list"][l]      # (B, F, D)

            # h_out_i = W_out[i] 
            W_out = self.fignn.get_graphlayer_weights(l, kind="out")  # (F, D, D)
            h_in_exp = h_in.unsqueeze(-1)                                # (B, F, D, 1)
            h_out_i = torch.matmul(W_out, h_in_exp).squeeze(-1)          # (B, F, D)

            src_strength = torch.relu(h_out_i).sum(dim=2)                 # (B, F)
            z_ij = g * (src_strength.unsqueeze(2) + gamma)                # (B, F, F)

            denom_j = z_ij.sum(dim=1, keepdim=True) + eps                 # (B, 1, F)
            R_edge_ij = z_ij / denom_j * R_node_scalar.unsqueeze(1)       # (B, F, F)

            # 累计边重要度
            pair_importance += R_edge_ij

            # 聚合到源节点（把每条边的相关性加到其 source）
            R_src = R_edge_ij.sum(dim=2)                                  # (B, F)
            R_node_scalar = R_src

            denom_i = z_ij.sum(dim=2, keepdim=True) + eps                  # (B, F, 1)
            T = z_ij / denom_i                                            # (B, F, F)
            T_list.append(T)

        field_importance = R_node_scalar  # (B, F)

        ret = {
            "field_importance": field_importance,
            "pair_importance": pair_importance
        }


        if len(T_list) >= 2 and F <= 200:  # 超过 200 复杂度有点高
            triple = torch.zeros(B, F, F, F, device=h_final.device)
            for idx in range(len(T_list) - 1):
                T2 = T_list[idx]      # (B,F,F)  出度
                T1 = T_list[idx + 1]  # (B,F,F)  入度
                T1_exp = T1.unsqueeze(3)            # (B,F,F,1)
                T2_exp = T2.unsqueeze(1)            # (B,1,F,F)
                path_strength = (T1_exp.unsqueeze(4) * T2_exp.unsqueeze(2))  # (B,F,F,1,1)*(B,1,F,F,1)
                path_strength = (T1[:, :, :, None] * T2[:, None, :, :])      # (B,F,F,F)
                triple += path_strength
            triple = triple / max(1, (len(T_list) - 1))
            ret["triple_importance"] = triple

        return ret


class FiGNN_Layer(nn.Module):
    def __init__(self, 
                 num_fields, 
                 embedding_dim,
                 gnn_layers=3,
                 reuse_graph_layer=False,
                 use_gru=True,
                 use_residual=True):
        super(FiGNN_Layer, self).__init__()
        self.num_fields = num_fields
        self.embedding_dim = embedding_dim
        self.gnn_layers = gnn_layers
        self.use_residual = use_residual
        self.reuse_graph_layer = reuse_graph_layer
        if reuse_graph_layer:
            self.gnn = GraphLayer(num_fields, embedding_dim)
        else:
            self.gnn = nn.ModuleList([GraphLayer(num_fields, embedding_dim)
                                      for _ in range(gnn_layers)])
        self.gru = nn.GRUCell(embedding_dim, embedding_dim) if use_gru else None
        self.src_nodes, self.dst_nodes = zip(*list(product(range(num_fields), repeat=2)))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.W_attn = nn.Linear(embedding_dim * 2, 1, bias=False)

    def build_graph_with_attention(self, feature_emb):
        src_emb = feature_emb[:, self.src_nodes, :]
        dst_emb = feature_emb[:, self.dst_nodes, :]
        concat_emb = torch.cat([src_emb, dst_emb], dim=-1)
        alpha = self.leaky_relu(self.W_attn(concat_emb))
        alpha = alpha.view(-1, self.num_fields, self.num_fields)
        mask = torch.eye(self.num_fields).to(feature_emb.device)
        alpha = alpha.masked_fill(mask.bool(), float('-inf'))
        graph = F.softmax(alpha, dim=-1) # batch x field x field without self-loops
        return graph

    def forward(self, feature_emb):
        g = self.build_graph_with_attention(feature_emb)
        h = feature_emb
        if getattr(self, "_enable_cache", False):
            self._cache = {"g_list": [], "h_in_list": [], "h_out_list": []}
        for i in range(self.gnn_layers):
            if self.reuse_graph_layer:
                a = self.gnn(g, h)
            else:
                a = self.gnn[i](g, h)
            if getattr(self, "_enable_cache", False):
                self._cache["h_in_list"].append(h)
                self._cache["g_list"].append(g)
            if self.gru is not None:
                a = a.view(-1, self.embedding_dim)
                h = h.view(-1, self.embedding_dim)
                h = self.gru(a, h)
                h = h.view(-1, self.num_fields, self.embedding_dim)
            else:
                h = a + h
            if self.use_residual:
                h += feature_emb
            if getattr(self, "_enable_cache", False):
                self._cache["h_out_list"].append(h)
        return h

    def enable_cache(self, enabled: bool = True):
        self._enable_cache = enabled

    def get_cache(self):
        return getattr(self, "_cache", {})

    def get_graphlayer_weights(self, layer_idx: int, kind: str = "out"):
        """
        取出第 layer_idx 层 GraphLayer 的权重矩阵。
        kind: "out" -> W_out  (F,D,D), "in" -> W_in (F,D,D)
        """
        glayer = self.gnn if self.reuse_graph_layer else self.gnn[layer_idx]
        if kind == "out":
            return glayer.W_out
        else:
            return glayer.W_in


class GraphLayer(nn.Module):
    def __init__(self, num_fields, embedding_dim):
        super(GraphLayer, self).__init__()
        self.W_in = torch.nn.Parameter(torch.Tensor(num_fields, embedding_dim, embedding_dim))
        self.W_out = torch.nn.Parameter(torch.Tensor(num_fields, embedding_dim, embedding_dim))
        nn.init.xavier_normal_(self.W_in)
        nn.init.xavier_normal_(self.W_out)
        self.bias_p = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, g, h):
        h_out = torch.matmul(self.W_out, h.unsqueeze(-1)).squeeze(-1) # broadcast multiply
        aggr = torch.bmm(g, h_out)
        a = torch.matmul(self.W_in, aggr.unsqueeze(-1)).squeeze(-1) + self.bias_p
        return a


class AttentionalPrediction(nn.Module):
    def __init__(self, num_fields, embedding_dim):
        super(AttentionalPrediction, self).__init__()
        self.mlp1 = nn.Linear(embedding_dim, 1, bias=False)
        self.mlp2 = nn.Sequential(nn.Linear(num_fields * embedding_dim, num_fields, bias=False),
                                  nn.Sigmoid())

    def forward(self, h):
        score = self.mlp1(h).squeeze(-1) # b x f
        weight = self.mlp2(h.flatten(start_dim=1)) # b x f
        if getattr(self, "_enable_cache", False):
            self._cache = {"score": score, "weight": weight}
        logit = (weight * score).sum(dim=1, keepdim=True)
        return logit

    def enable_cache(self, enabled: bool = True):
        self._enable_cache = enabled

    def get_cache(self):
        return getattr(self, "_cache", {})



