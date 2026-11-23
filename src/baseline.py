#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SVM Baseline with RFE
# Modified to align with project data format

import pandas as pd
import numpy as np
import math
import random
import argparse
import sys
import os

from sklearn import svm
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import auc
from sklearn.metrics import RocCurveDisplay
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

from constants import Config
from logger_config import logger
import constants as const

parser = argparse.ArgumentParser(description="Run SVM Baseline for Dyslexia Classification")
parser.add_argument("--subjpred", dest="batch_subjects", action="store_true")
parser.add_argument("--textpred", dest="batch_subjects", action="store_false")
parser.add_argument("--test", dest="test", action="store_true", default=False, help="test in small dataset")
parser.add_argument("--label", dest="label", type=str, default="group1", help="Target label")
parser.add_argument("--class-num", dest="class_num", type=int, default=2, help="Number of classes")
parser.add_argument("--mission", dest="mission", type=str, default="classification", choices=["classification", "prediction"], help="Type of prediction task")
parser.add_argument("--dataset", dest="dataset", type=str, default="L1", choices=["L1", "L2"], help="Dataset to use: L1 or L2")
parser.set_defaults(batch_subjects=True)
args = parser.parse_args()

# 初始化全局配置
config = Config()
config.batch_subjects = args.batch_subjects
config.test = args.test
config.label = args.label
config.num_test_subjects = 20
config.class_num = args.class_num
config.mission = args.mission

# 根据命令行参数设置数据集类型
if args.dataset == "L1":
    config.L1 = True
    config.L2 = False
    config.LHQ = False  
    config.label == "group1"
elif args.dataset == "L2":
    config.L1 = False
    config.L2 = True
    config.LHQ = True 
    config.label = "11.1 [Rating for current ability] Language 1" 

np.random.seed(config.seed)
random.seed(config.seed)

NUM_FOLDS = 10
BATCH_SUBJECTS = config.batch_subjects
EXCLUDE_MISSING = False
ID = "subj"
GROUP = config.label
def _process_l2_data(sacc_file):
    """处理L2数据，包括LHQ数据合并和统计分析"""
    LHQ = pd.read_excel("./data/L2/L2_Adults_LHQ.xlsx", usecols="b,c,d,ag:ak", engine='openpyxl')
    LHQ = LHQ.rename(columns={"OpenNeuroID": "subj"})
    LHQ["subj"] = LHQ["subj"] + 52
    if "2. Sex" in LHQ.columns:
        LHQ["2. Sex"] = LHQ["2. Sex"].map({"M": 1, "F": 2})
        LHQ = LHQ.rename(columns={"2. Sex": "gender"})
        
    lang_col = config.label
    if lang_col in LHQ.columns:
        LHQ[lang_col] = LHQ[lang_col].map(
            lambda x: 1 if (isinstance(x, str) and "Chinese" in x) else
                    (2 if (isinstance(x, str) and "English" in x) else x)
        )
        logger.info(f"merge LHQ: {LHQ.shape}")
    lhq_cols = LHQ.columns[4:8]         
    LHQ['lang1sum'] = LHQ[lhq_cols].sum(axis=1, skipna=False)
    config.label = lang_col
    sacc_file = pd.merge(sacc_file, LHQ, on="subj", how="left")
    
    # 严格清洗处理
    if config.strict_clean:
        mask_to_drop = (
            ((sacc_file['subj'] >= 53) & (sacc_file['subj'] <= 80) & (sacc_file[lang_col] == 1)) |
            ((sacc_file['subj'] >= 81) & (sacc_file['subj'] <= 108) & (sacc_file[lang_col] == 2))
        )
        sacc_file = sacc_file[~mask_to_drop]

        # 输出剩余被试信息
        remaining_subj = sorted(sacc_file['subj'].unique())
        logger.info(f"删除后剩余被试: {remaining_subj}")
        logger.info(f"剩余被试总数: {len(remaining_subj)}")
    
    logger.info(f"merge LHQ: {sacc_file.shape}")
    sacc_file = sacc_file.dropna(subset=["text_id", "lang1sum", lang_col])
    
    return sacc_file
def clean_data(sacc_file, test=False):
    logger.info(f"clean before: {sacc_file.shape}")
    if config.L1 and config.demo:
        compreh = pd.read_excel("./data/L1/eyetracking.xlsx", sheet_name="Sheet2")
        compreh = compreh.rename(columns={"ID": "subj"})
        sacc_file = sacc_file.merge(
            compreh[["subj", "gender", "Age", "PPVT Normed", "Raven’s Raw Scores", "Astronomy", "Engineer", "Environment", "Math", "Physics", "Technology"]],
            on="subj",
            how="left"
        )
        logger.info(f"merge compreh: {sacc_file.shape}")
        sacc_file = sacc_file.dropna(subset=["text_id", "PPVT Normed", "Raven’s Raw Scores", "Astronomy"])
    # 处理L2数据
    if config.L2 and config.LHQ:
        sacc_file = _process_l2_data(sacc_file)
        
    if not (config.LHQ and config.demo):
        # 18、41数据缺失；text_id\行为有缺失
        sacc_file = sacc_file.dropna(subset=["text_id"])
    logger.info(f"clean after dropna: {sacc_file.shape}")
    if test:
        sacc_file = sacc_file[sacc_file["subj"] <= config.num_test_subjects]
    if config.feature_level == "word":
        variables_to_fill = {
        'IA_FIRST_FIXATION_DURATION': -1,
        'IA_FIRST_FIXATION_TIME': -1,
        # 'IA_SECOND_FIXATION_TIME': -1,
        # 'IA_SECOND_FIXATION_DURATION': -1,
        # 'IA_THIRD_FIXATION_DURATION': -1,
        # 'IA_THIRD_FIXATION_TIME': -1,
        'IA_REGRESSION_IN_COUNT': 0,
        'IA_REGRESSION_OUT_COUNT': 0,
        'IA_REGRESSION_PATH_DURATION': -1,
        "TRIAL_DWELL_TIME": -1, 
        "TRIAL_FIXATION_COUNT": 0, 
        "TRIAL_IA_COUNT": 0,
        "TRIAL_INDEX": 0, 
        "Skip_Count": 0, 
        "Count_Regress_Out": 0,
        config.label: -1
        }
    else:
        variables_to_fill = {
        "TRIAL_DWELL_TIME": -1, 
        "TRIAL_FIXATION_COUNT": 0, 
        "TRIAL_IA_COUNT": 0,
        "TRIAL_INDEX": 0, 
        "Skip_Count": 0, 
        "Count_Regress_Out": 0,
        config.label: 0
        }
    # 特征缺失填充 
    for feature, fill_value in variables_to_fill.items():
        missing_mask = sacc_file[feature].isna() | (sacc_file[feature] == '.')
        if missing_mask.any():
            sacc_file.loc[missing_mask, feature] = fill_value
    logger.info(f"subj num: {sacc_file['subj'].nunique()}")
    # 异常值去除 - 对于眼动值，去除极端异常值
    numeric_features = list(variables_to_fill.keys())
    
    before_outlier_removal = len(sacc_file)
    
    for feature in numeric_features:
        fill_value = variables_to_fill[feature]
        # 只对非缺失值进行异常值检测
        non_missing_data = sacc_file[sacc_file[feature] != fill_value]
        
        if len(non_missing_data) == 0:
            logger.info(f"特征 {feature}: 所有值都是缺失值，跳过异常值检测")
            continue
            
        # 对于眼动时间相关特征（持续时间、时间），去除极端大的异常值
        if 'DURATION' in feature or 'TIME' in feature:
            Q1 = non_missing_data[feature].quantile(0.25)
            Q3 = non_missing_data[feature].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR 
            upper_bound = Q3 + 3 * IQR  
            
            # 记录异常值数量（只检测非缺失值中的异常值）
            outliers = non_missing_data[(non_missing_data[feature] < lower_bound) | (non_missing_data[feature] > upper_bound)]
            if len(outliers) > 0:
                logger.info(f"特征 {feature}: 发现 {len(outliers)} 个异常值 (范围: {lower_bound:.2f} - {upper_bound:.2f})")
            
            # 去除异常值（保留缺失值）
            sacc_file = sacc_file[~((sacc_file[feature] != fill_value) & ((sacc_file[feature] < lower_bound) | (sacc_file[feature] > upper_bound)))]
        
        # 对于计数类特征（REGRESSION_COUNT），去除极端大的值
        elif 'COUNT' in feature:
            # 计数类特征通常有上限，去除超过合理范围的值
            upper_limit = non_missing_data[feature].quantile(0.99)  # 去除99%分位数以上的值
            outliers = non_missing_data[non_missing_data[feature] > upper_limit]
            if len(outliers) > 0:
                logger.info(f"特征 {feature}: 发现 {len(outliers)} 个异常值 (上限: {upper_limit:.2f})")
            
            # 去除异常值（保留缺失值）
            sacc_file = sacc_file[~((sacc_file[feature] != fill_value) & (sacc_file[feature] > upper_limit))]
    
    # 记录异常值去除后的数据量变化
    after_outlier_removal = len(sacc_file)
    removed_outliers = before_outlier_removal - after_outlier_removal
    if removed_outliers > 0:
        logger.info(f"异常值去除: 删除 {removed_outliers} 条记录，剩余 {after_outlier_removal} 条")
        
    if config.mission == "classification":
        # 确保类别从 0 开始
        # logger.info(f"group label min: {sacc_file[config.label].min()}")
        sacc_file[config.label] = sacc_file[config.label] - 1
        assert sacc_file[config.label].min() >= 0, "Invalid group labels: negative values found"
    else:
        # 标准化特征 
        # 回归任务中，如果输入特征（X）和目标值（y）的数值范围差异很大（例如，X 的值在 [0, 1] 范围内，而 y 的值在 [1000, 10000] 范围内），模型可能难以学习，导致损失值非常大。
        for feature in numeric_features:
            mean = sacc_file[feature].mean()
            std = sacc_file[feature].std()
            if std == 0:  # 避免除以 0
                std = 1
            sacc_file[feature] = (sacc_file[feature] - mean) / std
                
    original_count = len(sacc_file)
    
    # subj=1存在重复去重
    if config.feature_level == "word":
        sacc_file = sacc_file.drop_duplicates(subset=["subj", "text_id", "sn", "wn"], keep="last")
    else:
        # 仅保留每个 subj,text_id 中 sn=1 的行;subj=1存在重复去重
        # sacc_file = sacc_file[sacc_file["sn"] == 1]
        sacc_file = sacc_file.drop_duplicates(subset=["subj", "text_id", "sn"], keep="first")
    

    logger.info(f"删除重复记录前: {original_count} 条")
    logger.info(f"删除重复记录后: {len(sacc_file)} 条")
    logger.info(f"clean after: {sacc_file.shape}")
    # logger.info(sacc_file["text_id"].value_counts())
    # 清洗后标签与被试分布检查
    try:
        label_col = config.label
        if label_col in sacc_file.columns:
            label_counts = sacc_file[label_col].value_counts(dropna=False)
            logger.info(f"Label distribution after cleaning:\n{label_counts.to_string()}")
            subj_label_summary = sacc_file.groupby('subj')[label_col].agg(['nunique', 'count'])
            subj_label_summary = subj_label_summary.rename(columns={'nunique': 'num_unique_labels', 'count': 'num_samples'})
            logger.info(f"Per-subject label summary (first 20 shown):\n{subj_label_summary.head(20).to_string()}")
    except Exception as e:
        logger.warning(f"Failed to compute label distribution summary: {e}")
    
    return sacc_file


def aggregate_data(data_df):
    """聚合数据，计算每个眼动追踪特征的均值和标准差"""
    # group data by subject
    if BATCH_SUBJECTS:
        grouped_data = data_df.groupby(ID)
    else:
        grouped_data = data_df.groupby([ID, 'sn'])

    # REDUNDANT_DATA = ['RECORDING_SESSION_LABEL', 'Sentence', 'IA_ID', 'Reading&voc', 'TRIAL_INDEX']
    # data_df = data_df.drop(REDUNDANT_DATA, axis=1)

    # 过滤掉非数值类型的列
    numeric_data_df = data_df.select_dtypes(include=[np.number])

    # calculate means and standard deviations of all ET features
    means = grouped_data[numeric_data_df.columns].mean()
    stds = grouped_data[numeric_data_df.columns].std()

    # join the means and standard deviations in one dataframe
    feature_group_df = means.join(stds, lsuffix="_mean", rsuffix="_std")

    return feature_group_df


def dataframe_to_vecs(data_df, folds):
    feature_folds = []
    label_folds = []
    # get subj column
    if BATCH_SUBJECTS:
        data_df[ID] = data_df.index
    else:
        all_subj_sent = data_df.index.to_numpy()
        data_df[ID] = [subj_sent[0] for subj_sent in all_subj_sent]
    # drop the group_mean and the group_std from the features
    # feature_df = data_df.drop(['group_mean', 'group_std'], axis=1)
    for _, fold in enumerate(folds):
        fold_data = data_df[data_df[ID].isin(fold)]
        # Extract features and labels
        features_df = fold_data.drop([GROUP+'_mean', GROUP+'_std', ID], axis=1)
        # Replace any remaining NaN/inf values with 0
        features_df = features_df.replace([np.inf, -np.inf], np.nan).fillna(0)
        feature_folds.append(features_df.to_numpy())
        
        labels_df = fold_data[[GROUP+'_mean']]
        # Replace any remaining NaN/inf values in labels with 0
        labels_df = labels_df.replace([np.inf, -np.inf], np.nan).fillna(0)
        label_folds.append(labels_df.to_numpy().transpose().flatten())
    return feature_folds, label_folds


def get_train_dev_test_splits(n_folds, i_test, j_dev, feature_splits, label_splits):
    counter = 0
    test_features = np.nan_to_num(feature_splits[i_test].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    test_labels = np.nan_to_num(label_splits[i_test].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    dev_features = np.nan_to_num(feature_splits[j_dev].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    dev_labels = np.nan_to_num(label_splits[j_dev].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    train_labels = np.array([])
    for idx, elem in enumerate(feature_splits):
        if idx != i_test and idx != j_dev:
            elem = np.nan_to_num(elem.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if counter == 0:
                train_features = elem
                counter += 1
            else:
                train_features = np.concatenate((train_features, elem), axis=0)

    for idx, elem in enumerate(label_splits):
        if idx != i_test and idx != j_dev:
            elem = np.nan_to_num(elem.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            train_labels = np.concatenate((train_labels, elem), axis=0)

    return train_features, dev_features, test_features, train_labels, dev_labels, test_labels


def svm_model(train_features, train_labels, param):
    # Clean the training features and labels to remove any NaN or infinite values
    train_features = np.array(train_features, dtype=np.float64)
    train_labels = np.array(train_labels, dtype=np.float64)
    
    # Replace any NaN or infinite values with 0
    train_features = np.nan_to_num(train_features, nan=0.0, posinf=0.0, neginf=0.0)
    train_labels = np.nan_to_num(train_labels, nan=0.0, posinf=0.0, neginf=0.0)
    
    classifier = svm.SVC(kernel='linear', C=param, probability=False)
    classifier.fit(train_features, train_labels)
    return classifier


def rfe_model(train_features, train_labels, param, n_features):
    # Clean the training features and labels to remove any NaN or infinite values
    train_features = np.array(train_features, dtype=np.float64)
    train_labels = np.array(train_labels, dtype=np.float64)
    
    # Replace any NaN or infinite values with 0
    train_features = np.nan_to_num(train_features, nan=0.0, posinf=0.0, neginf=0.0)
    train_labels = np.nan_to_num(train_labels, nan=0.0, posinf=0.0, neginf=0.0)
    
    # define the classifier model
    classifier = svm.SVC(kernel='linear', C=param, probability=False)

    # recursive feature selection
    selector = RFE(classifier, n_features_to_select=n_features, step=1)
    selector = selector.fit(train_features, train_labels)

    return selector

def evaluate(model, features, labels):
    pred = model.predict(features)
    recall = recall_score(labels, pred, average='macro', zero_division=0) 
    precision = precision_score(labels, pred, average='macro', zero_division=0) 
    f1 = f1_score(labels, pred, average='macro', zero_division=0)  
    accuracy = accuracy_score(labels, pred)
    return [accuracy, precision, recall, f1]


def compare_hyperparameters(train_features, train_labels, dev_features, dev_labels, c_params, n_features): 
    # array that collect the scores for each param and each number of features
    eval_scores_all_params = np.zeros([len(c_params), n_features, 4])
    
    # Clean features and labels to remove any NaN or infinite values
    train_features = np.nan_to_num(train_features.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    train_labels = np.nan_to_num(train_labels.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    dev_features = np.nan_to_num(dev_features.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    dev_labels = np.nan_to_num(dev_labels.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    
    # for each parameter and each number of feature train a classifier
    for param in c_params:
        for feature in range(n_features, 0, -1):
            rfe = rfe_model(train_features, train_labels, param, feature)
            # evaluate the classifier on the dev set
            scores_per_feature = evaluate(rfe, dev_features, dev_labels)
            # include the scores in the score array
            eval_scores_all_params[c_params.index(param), feature-1] += scores_per_feature
        
    return np.array(eval_scores_all_params)
def nested_cv_rfe(feature_folds, label_folds, n_folds, c_params, n_features):
    # array to collect the scores during training
    scores = np.zeros([n_folds, len(c_params), n_features, 4])
    scores_per_feature = np.zeros([n_folds, n_features, 4])
    # lists to collect the best params and the best number of features per fold and the final evaluations per fold
    best_params = []
    best_n_features = []
    CV_eval = []

    # set index for test set
    for i_test in range(n_folds):
        # set index for dev set
        for j_dev in range(n_folds):
            # try each combination of test and dev sets
            if i_test != j_dev:
                train_features, dev_features, test_features, train_labels, dev_labels, test_labels = get_train_dev_test_splits(
                    n_folds, i_test, j_dev, feature_folds, label_folds)
                
                # 检查数据集是否为空
                if len(train_features) == 0 or len(dev_features) == 0 or len(test_features) == 0:
                    continue

                scaler = MinMaxScaler()
                train_features = scaler.fit_transform(train_features)
                dev_features = scaler.transform(dev_features)
                # compare the 8 hyperparameters on each test - dev combination
                scores[i_test] += compare_hyperparameters(train_features, train_labels, dev_features, dev_labels,
                                                          c_params, n_features)

        # calculate the mean of evaluations for each parameter over all n_folds-1 dev sets
        # (-1, because one fold is always excluded as test set)
        scores[i_test] /= (n_folds - 1)

         # for each fold, extract the index of the best parameter and best number of features regarding f1-score
        f1 = scores[i_test, :, :, 3]
        # returns a tuple with indices (row, column) for the max value: row corresponds to param, column to n_features
        indices = np.unravel_index(np.argmax(f1), f1.shape)
        # retrieve best parameter from list via its index
        best_param = c_params[indices[0]]
        best_params.append(best_param)
        # retrieve best number of features by adding 1 to its index (since index starts at 0)
        best_n_feature = indices[1] + 1
        best_n_features.append(best_n_feature)

        # train RFE model using best hyperparameter from inner cross-validation, on 90% train data (no dev set)
        train_features_fold, dev_features_fold, test_features_fold, train_labels_fold, dev_labels_fold, test_labels_fold = get_train_dev_test_splits(
            n_folds, i_test, i_test, feature_folds, label_folds)
        
        # 检查数据集是否为空
        if len(train_features_fold) == 0 or len(test_features_fold) == 0:
            continue

        scaler = MinMaxScaler()
        train_features_fold = scaler.fit_transform(train_features_fold)
        test_features_fold = scaler.transform(test_features_fold)

        final_model = rfe_model(train_features_fold, train_labels_fold, best_param, best_n_feature)
        test_scores = evaluate(final_model, test_features_fold, test_labels_fold)

        # 使用OneVsRestClassifier处理多分类问题
        ovr_classifier = OneVsRestClassifier(final_model)
        ovr_classifier.fit(train_features_fold, train_labels_fold)
        y_score = ovr_classifier.decision_function(test_features_fold)

        # 将标签二值化
        test_labels_binarized = label_binarize(test_labels_fold, classes=ovr_classifier.classes_)

        # 为每个类别存储当前折叠的ROC数据
        fold_tprs = []
        fold_aucs = []
        
        # 计算每个类的ROC曲线和AUC
        for i in range(len(ovr_classifier.classes_)):
            # 检查索引是否在有效范围内
            if i >= test_labels_binarized.shape[1]:
                logger.warning(f"类别索引 {i} 超出范围，跳过ROC计算")
                continue
                
            # 检查当前类别是否有正样本和负样本
            current_class_labels = test_labels_binarized[:, i]
            
            # 检查是否有正样本和负样本
            if np.sum(current_class_labels) == 0:
                logger.warning(f"类别 {i} 没有正样本，跳过ROC计算")
                continue
            if np.sum(current_class_labels) == len(current_class_labels):
                logger.warning(f"类别 {i} 没有负样本，跳过ROC计算")
                continue
            
            # 处理二分类情况：y_score可能是一维数组
            if y_score.ndim == 1:
                # 二分类：只有一个类的分数
                if i == 0:
                    fpr, tpr, _ = roc_curve(test_labels_binarized[:, i], y_score)
                    roc_auc = auc(fpr, tpr)
                    mean_fpr = np.linspace(0, 1, 100)
                    interp_tpr = np.interp(mean_fpr, fpr, tpr)
                    interp_tpr[0] = 0.0
                    fold_tprs.append(interp_tpr)
                    fold_aucs.append(roc_auc)
            else:
                # 多分类：每个类都有分数
                # 检查y_score的列数是否足够
                if i < y_score.shape[1]:
                    fpr, tpr, _ = roc_curve(test_labels_binarized[:, i], y_score[:, i])
                    roc_auc = auc(fpr, tpr)
                    mean_fpr = np.linspace(0, 1, 100)
                    interp_tpr = np.interp(mean_fpr, fpr, tpr)
                    interp_tpr[0] = 0.0
                    fold_tprs.append(interp_tpr)
                    fold_aucs.append(roc_auc)
                else:
                    logger.warning(f"类别 {i} 的分数数组索引超出范围，跳过ROC计算")
        
        # 存储当前折叠的所有类别数据
        # 初始化 tprs 和 aucs 列表（若尚未定义）
        if 'tprs' not in locals():
            tprs = []
        if 'aucs' not in locals():
            aucs = []
        tprs.append(fold_tprs)
        aucs.append(fold_aucs)

        # append the best scores per fold to the final evaluation list
        CV_eval += [test_scores]

    # calcualte the mean evaluation scores over all n_folds
    final_scores_mean = np.mean(CV_eval, axis=0)
    final_scores_std = np.std(CV_eval, axis=0)
    logger.info(f"final scores mean: {final_scores_mean}")
    logger.info(f"final scores sd: {final_scores_std}")
    logger.info(f"Fold {i_test + 1} evaluation scores: {test_scores}")
    logger.info(f"Current CV_eval: {CV_eval}")
    
    # 重新组织ROC数据：按类别而不是按折叠
    class_tprs = []
    class_aucs = []
    
    # 确定最大类别数量（不同fold可能有不同数量的有效类别）
    max_classes = max(len(fold_tprs) for fold_tprs in tprs) if tprs else 0
    
    for class_idx in range(max_classes):
        class_fold_tprs = []
        class_fold_aucs = []
        
        for fold_idx in range(len(tprs)):
            # 检查当前fold是否有这个类别的数据
            if class_idx < len(tprs[fold_idx]):
                class_fold_tprs.append(tprs[fold_idx][class_idx])
                class_fold_aucs.append(aucs[fold_idx][class_idx])
            else:
                # 如果当前fold没有这个类别的数据，跳过
                logger.warning(f"Fold {fold_idx} 没有类别 {class_idx} 的ROC数据，跳过")
        
        # 只有当有至少一个fold有这个类别的数据时才添加
        if class_fold_tprs:
            class_tprs.append(class_fold_tprs)
            class_aucs.append(class_fold_aucs)
        else:
            logger.warning(f"没有任何fold有类别 {class_idx} 的有效ROC数据")
    
    logger.info(f"重新组织后的ROC数据: {len(class_tprs)} 个类别，每个类别有 {[len(tprs) for tprs in class_tprs]} 个fold的数据")
    
    return final_scores_mean, final_scores_std, best_params, best_n_features, CV_eval, class_tprs, class_aucs
def load_project_data():
    """使用项目的预处理管道加载数据"""
    if config.L1:
        usecols = config.features + config.sti_features + [config.label, config.rawlabel]
        rawdata = pd.read_excel("./data/L1/eyetracking.xlsx", sheet_name="eyetracking", usecols=usecols)
    elif config.L2:
        usecols = config.features + config.sti_features + [config.rawlabel]
        rawdata = pd.read_excel("./data/L2/L2_Adult_eyetracking_split.xlsx", sheet_name="Sheet1", usecols=usecols)
    else:
        usecols = config.features + config.sti_features + [config.label, config.rawlabel]
        rawdata1 = pd.read_excel("./data/L1/eyetracking.xlsx", sheet_name="eyetracking", usecols=usecols)
        rawdata2 = pd.read_excel("./data/L2/L2_Adult_eyetracking_split.xlsx", sheet_name="Sheet1", usecols=usecols)
        # 合并两个数据文件
        rawdata = pd.concat([rawdata1, rawdata2], ignore_index=True)
    
    rawdata = rawdata.dropna(subset=[config.rawlabel])
    
    # 根据配置选择特征
    if config.L1 and config.demo:
        features = config.features + config.sti_features + config.L1plusdemo
    elif config.L2 and config.LHQ:
        features = config.features + config.sti_features + config.L2changelable
    else:
        features = config.features + config.sti_features
    
    # 清洗数据
    data = clean_data(rawdata, test=config.test)
    return data

def create_folds(data_df):
    """创建与项目一致的交叉验证折叠"""
    # 确保GROUP变量引用正确的标签列
    grouped = data_df.groupby(GROUP)
    subjects_by_group = {group: df[ID].unique() for group, df in grouped}
    
    n_folds = NUM_FOLDS
    folds = [[] for _ in range(n_folds)]

    logger.info(f"Number of unique groups: {len(subjects_by_group)}")
    for group, subjects in subjects_by_group.items():
        logger.info(f"Group {group}: {len(subjects)} subjects")

    # 对每个组的受试者进行随机打乱并分配到折叠中
    for group, subjects in subjects_by_group.items():
        random.shuffle(subjects)
        for i, subj in enumerate(subjects):
            folds[i % n_folds].append(subj)

    # 随机打乱每个折叠中的受试者顺序
    for fold in folds:
        random.shuffle(fold)
    
    return folds, subjects_by_group

def main():
    mean_fpr = np.linspace(0, 1, 100)
    fig, ax = plt.subplots()
    
    # 使用项目的数据加载方式
    data_df = load_project_data()
    
    # 创建交叉验证折叠
    folds, subjects_by_group = create_folds(data_df)

    # 打印每个fold中每个受试者的数量
    for i, fold in enumerate(folds):
        logger.info(f"Fold {i + 1} has {len(fold)} subjects")
        logger.info(f"Subjects in Fold {i + 1}: {fold}")
        for subj in fold:
            subj_data_count = data_df[data_df[ID] == subj].shape[0]
            logger.info(f"Subject {subj} has {subj_data_count} data points")

    # 聚合数据：计算每个眼动追踪（ET）测量的均值和标准差
    feature_group_df = aggregate_data(data_df)
    feature_folds, label_folds = dataframe_to_vecs(feature_group_df, folds)
    
    n_features = 20
    c_params = [0.1, 0.5, 1, 5, 10, 50, 100, 500]

    final_scores, final_scores_std, best_params, best_n_features, CV_eval, class_tprs, class_aucs = nested_cv_rfe(
        feature_folds, label_folds, NUM_FOLDS, c_params, n_features
    )

    ax.plot([0, 1], [0, 1], linestyle="--", lw=2, color="r", label="Chance", alpha=0.8)

    # 为每个类别绘制ROC曲线
    colors = ['blue', 'green', 'orange', 'purple', 'brown']
    for class_idx, (class_tpr, class_auc) in enumerate(zip(class_tprs, class_aucs)):
        mean_tpr = np.mean(class_tpr, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = np.mean(class_auc)
        std_auc = np.std(class_auc)
        
        ax.plot(
            mean_fpr,
            mean_tpr,
            color=colors[class_idx % len(colors)],
            label=f'Class {class_idx} (AUC = {mean_auc:.2f} ± {std_auc:.2f})',
            lw=2,
            alpha=0.8,
        )

        std_tpr = np.std(class_tpr, axis=0)
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        ax.fill_between(
            mean_fpr,
            tprs_lower,
            tprs_upper,
            color=colors[class_idx % len(colors)],
            alpha=0.2,
        )
    
    logger.info(f"Class AUCs: {[np.mean(auc) for auc in class_aucs]}")
    logger.info(f"CV_eval: {CV_eval}")

    ax.set(
        xlim=[-0.05, 1.05],
        ylim=[-0.05, 1.05],
        title="ROC Baseline",
    )
    ax.legend(loc="lower right", fontsize=3)
    date = datetime.now().strftime('%Y%m%d-%H:%M')
    pred_level = 'subjectpred' if BATCH_SUBJECTS else 'textpred'
    
    # 确保保存目录存在
    os.makedirs("./data/svm", exist_ok=True)
    
    plt.savefig(f"./data/svm/svm_roc_baseline_{pred_level}_{date}.png", bbox_inches='tight', dpi=500)


    final_scores = np.insert(final_scores, 0, np.mean([np.mean(auc) for auc in class_aucs]), axis=0)
    final_scores_std = np.insert(final_scores_std, 0, np.std([auc for class_auc in class_aucs for auc in class_auc]), axis=0)
    out_str = ""
    with open(f"./svm_baseline_scores_{pred_level}.txt", 'w') as f:
        for i in range(len(final_scores)):
            out_str += f"{round(final_scores[i],2):1.2f} {{{round(final_scores_std[i],2):1.2f}}}"
        f.write(out_str)

if __name__ == '__main__':
    raise SystemExit(main())
