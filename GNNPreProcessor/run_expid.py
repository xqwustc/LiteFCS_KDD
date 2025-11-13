import os
os.chdir(os.path.dirname(os.path.realpath(__file__)))
import sys
import logging
import fuxictr_version
from fuxictr import datasets
from datetime import datetime
from fuxictr.utils import load_config, set_logger, print_to_json, print_to_list
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import RankDataLoader
from fuxictr.pytorch.torch_utils import seed_everything
from fuxictr.preprocess import FeatureProcessor, build_dataset
import src
import gc
import argparse
import os
from pathlib import Path


def save_explanations_to_csv(feature_map, explain_res, out_file='gnnlrp_explain.csv'):
    import torch, numpy as np
    field = explain_res['field_importance']
    pair = explain_res['pair_importance']
    triple = explain_res.get('triple_importance', None)
    if isinstance(field, torch.Tensor): field = field.detach().cpu().numpy()
    if isinstance(pair, torch.Tensor): pair = pair.detach().cpu().numpy()
    if isinstance(triple, torch.Tensor): triple = triple.detach().cpu().numpy()
    try:
        field_names = list(feature_map.features.keys())
    except Exception:
        field_names = [f'f{i}' for i in range(field.shape[1])]
    lines = []
    # 一阶：降序
    field_mean = field.mean(axis=0)
    field_items = [(field_names[i], float(field_mean[i])) for i in range(len(field_names))]
    field_items.sort(key=lambda x: x[1], reverse=True)
    for name, val in field_items:
        lines.append(f"{name},{val}")
    pair_mean = pair.mean(axis=0)
    Fnum = pair_mean.shape[0]
    # 二阶（无序）：对相同集合的不同顺序取平均值，只保留 i<j 的情况；降序
    pair_dict = {}  # key: (min_idx, max_idx), value: (sum_val, count)
    for i in range(Fnum):
        for j in range(Fnum):
            if i == j:
                continue
            # 将 (i,j) 和 (j,i) 映射到同一个键
            key_tuple = (min(i, j), max(i, j))
            val = float(pair_mean[i, j])
            if key_tuple not in pair_dict:
                pair_dict[key_tuple] = [0.0, 0]
            pair_dict[key_tuple][0] += val
            pair_dict[key_tuple][1] += 1
    pair_items = []
    for (i, j), (sum_val, count) in pair_dict.items():
        avg_val = sum_val / count
        pair_items.append((f"{field_names[i]}&{field_names[j]}", avg_val))
    pair_items.sort(key=lambda x: x[1], reverse=True)
    for key, val in pair_items:
        lines.append(f"{key},{val}")
    if triple is not None:
        tri_mean = triple.mean(axis=0)
        if Fnum <= 200:
            # 三阶：对相同集合的不同顺序取平均值，只保留排序后的情况；降序
            triple_dict = {}  # key: tuple(sorted([i,j,k])), value: (sum_val, count)
            for i in range(Fnum):
                for j in range(Fnum):
                    for k in range(Fnum):
                        if i == j or j == k or i == k:
                            continue
                        # 将所有排列映射到同一个键（排序后的三元组）
                        key_tuple = tuple(sorted([i, j, k]))
                        val = float(tri_mean[i, j, k])
                        if key_tuple not in triple_dict:
                            triple_dict[key_tuple] = [0.0, 0]
                        triple_dict[key_tuple][0] += val
                        triple_dict[key_tuple][1] += 1
            triple_items = []
            for (i, j, k), (sum_val, count) in triple_dict.items():
                avg_val = sum_val / count
                triple_items.append((f"{field_names[i]}&{field_names[j]}&{field_names[k]}", avg_val))
            triple_items.sort(key=lambda x: x[1], reverse=True)
            for key, val in triple_items:
                lines.append(f"{key},{val}")
    with open(out_file, 'w') as fw:
        fw.write('\n'.join(lines))


if __name__ == '__main__':
    ''' 
    Usage: python run_expid.py --config {config_dir} --expid {experiment_id} --gpu {gpu_device_id}
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./config/', help='The config directory.')
    parser.add_argument('--expid', type=str, default='DeepFM_test', help='The experiment id to run.')
    parser.add_argument('--gpu', type=int, default=-1, help='The gpu index, -1 for cpu')
    args = vars(parser.parse_args())
    
    experiment_id = args['expid']
    params = load_config(args['config'], experiment_id)
    params['gpu'] = args['gpu']
    set_logger(params)
    logging.info("Params: " + print_to_json(params))
    seed_everything(seed=params['seed'])

    data_dir = os.path.join(params['data_root'], params['dataset_id'])
    feature_map_json = os.path.join(data_dir, "feature_map.json")
    if params["data_format"] == "csv":
        # Build feature_map and transform data
        feature_encoder = FeatureProcessor(**params)
        params["train_data"], params["valid_data"], params["test_data"] = \
            build_dataset(feature_encoder, **params)
    feature_map = FeatureMap(params['dataset_id'], data_dir)
    feature_map.load(feature_map_json, params)
    logging.info("Feature specs: " + print_to_json(feature_map.features))
    
    model_class = getattr(src, params['model'])
    model = model_class(feature_map, **params)
    model.count_parameters() # print number of parameters used in model

    train_gen, valid_gen = RankDataLoader(feature_map, stage='train', **params).make_iterator()
    model.fit(train_gen, validation_data=valid_gen, **params)

    logging.info('****** Validation evaluation ******')
    valid_result = model.evaluate(valid_gen)
    del train_gen, valid_gen
    gc.collect()
    
    test_result = {}
    if params["test_data"]:
        logging.info('******** Test evaluation ********')
        test_gen = RankDataLoader(feature_map, stage='test', **params).make_iterator()

        # added by wth
        logging.info('******** Save features importance ********')
        try:
            explain_res = model.explain(test_gen)
            save_explanations_to_csv(feature_map, explain_res, out_file='gnnlrp_explain.csv')
        except Exception as e:
            logging.warning(f"Explain skipped due to error: {e}")

        test_result = model.evaluate(test_gen)
    
    result_filename = Path(args['config']).name.replace(".yaml", "") + '.csv'
    logging.info("Result saved at: " + result_filename)
    with open(result_filename, 'a+') as fw:
        fw.write(' {},[command] python {},[exp_id] {},[dataset_id] {},[train] {},[val] {},[test] {}\n' \
            .format(datetime.now().strftime('%Y%m%d-%H%M%S'), 
                    ' '.join(sys.argv), experiment_id, params['dataset_id'],
                    "N.A.", print_to_list(valid_result), print_to_list(test_result)))
