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
        'group1': 0
        }
    else:
        variables_to_fill = {
        "TRIAL_DWELL_TIME": -1, 
        "TRIAL_FIXATION_COUNT": 0, 
        "TRIAL_IA_COUNT": 0,
        "TRIAL_INDEX": 0, 
        "Skip_Count": 0, 
        "Count_Regress_Out": 0,
        'group1': 0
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
        feature_folds.append(
            fold_data.drop([GROUP+'_mean', GROUP+'_std', ID], axis=1).to_numpy()
        )
        label_folds.append(fold_data[[GROUP+'_mean']].to_numpy().transpose().flatten())
    return feature_folds, label_folds


def get_train_dev_test_splits(n_folds, i_test, j_dev, feature_splits, label_splits):
    counter = 0
    test_features = feature_splits[i_test]
    test_labels = label_splits[i_test]

    dev_features = feature_splits[j_dev]
    dev_labels = label_splits[j_dev]

    train_labels = np.array([])
    for idx, elem in enumerate(feature_splits):
        if idx != i_test and idx != j_dev:
            if counter == 0:
                train_features = elem
                counter += 1
            else:
                train_features = np.concatenate((train_features, elem), axis=0)

    for idx, elem in enumerate(label_splits):
        if idx != i_test and idx != j_dev:
            train_labels = np.concatenate((train_labels, elem), axis=0)

    return train_features, dev_features, test_features, train_labels, dev_labels, test_labels


def svm_model(train_features, train_labels, param):
    classifier = svm.SVC(kernel='linear', C=param, probability=False)
    classifier.fit(train_features, train_labels)
    return classifier


def rfe_model(train_features, train_labels, param, n_features):
    # define the classifier model
    classifier = svm.SVC(kernel='linear', C=param, probability=False)

    # recursive feature selection
    selector = RFE(classifier, n_features_to_select=n_features, step=1)
    selector = selector.fit(train_features, train_labels)

    return selector

def evaluate(model, features, labels):
    pred = model.predict(features)
    recall = recall_score(labels, pred, average='macro') 
    precision = precision_score(labels, pred, average='macro') 
    f1 = f1_score(labels, pred, average='macro')  
    accuracy = accuracy_score(labels, pred)
    return [accuracy, precision, recall, f1]


def compare_hyperparameters(train_features, train_labels, dev_features, dev_labels, c_params, n_features): 
    # array that collect the scores for each param and each number of features
    eval_scores_all_params = np.zeros([len(c_params), n_features, 4])
    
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

        # 计算每个类的ROC曲线和AUC
        for i in range(len(ovr_classifier.classes_)):
            fpr, tpr, _ = roc_curve(test_labels_binarized[:, i], y_score[:, i])
            roc_auc = auc(fpr, tpr)
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(roc_auc)
            ax.plot(fpr, tpr, lw=1, alpha=0.3, label=f'ROC fold {i_test + 1} class {ovr_classifier.classes_[i]} (AUC = {roc_auc:.2f})')

        # append the best scores per fold to the final evaluation list
        CV_eval += [test_scores]

    # calcualte the mean evaluation scores over all n_folds
    final_scores_mean = np.mean(CV_eval, axis=0)
    final_scores_std = np.std(CV_eval, axis=0)
    print('final scores mean :', final_scores_mean)
    print('final scores sd: ', final_scores_std)
    print(f"Fold {i_test + 1} evaluation scores: {test_scores}")
    print(f"Current CV_eval: {CV_eval}")
    return final_scores_mean, final_scores_std, best_params, best_n_features, CV_eval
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
def main():
    tprs = []
    aucs = []
    mean_fpr = np.linspace(0, 1, 100)
    fig, ax = plt.subplots()
    data_df = load_project_data()

    grouped = data_df.groupby(GROUP)

    # 存储每个受试者ID
    subjects_by_group = {group: df[ID].unique() for group, df in grouped}

    # 聚合数据：计算每个眼动追踪（ET）测量的均值和标准差
    feature_group_df = aggregate_data(data_df)

    n_folds = NUM_FOLDS
    folds = [[] for _ in range(n_folds)]

    # 对每个组的受试者进行随机打乱并分配到折叠中
    for group, subjects in subjects_by_group.items():
        random.shuffle(subjects)
        for i, subj in enumerate(subjects):
            folds[i % n_folds].append(subj)

    # 随机打乱每个折叠中的受试者顺序
    for fold in folds:
        random.shuffle(fold)

    # 打印每个fold中每个受试者的数量
    for i, fold in enumerate(folds):
        print(f"Fold {i + 1} has {len(fold)} subjects")
        print(f"Subjects in Fold {i + 1}: {fold}")
        for subj in fold:
            subj_data_count = data_df[data_df[ID] == subj].shape[0]
            print(f"Subject {subj} has {subj_data_count} data points")

    feature_folds, label_folds = dataframe_to_vecs(feature_group_df, folds)
    n_features = 20
    c_params = [0.1, 0.5, 1, 5, 10, 50, 100, 500]

    final_scores, final_scores_std, best_params, best_n_features, CV_eval = nested_cv_rfe(feature_folds, label_folds, n_folds, c_params,
                                                                        n_features)

    ax.plot([0, 1], [0, 1], linestyle="--", lw=2, color="r", label="Chance", alpha=0.8)

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = auc(mean_fpr, mean_tpr)
    print('mean auc :', mean_auc)
    std_auc = np.std(aucs)
    print("auc:", np.mean(aucs), np.std(aucs))
    print(CV_eval)
    ax.plot(
        mean_fpr,
        mean_tpr,
        color="b",
        label=r"Mean ROC (AUC = %0.2f $\pm$ %0.2f)" % (mean_auc, std_auc),
        lw=2,
        alpha=0.8,
    )

    std_tpr = np.std(tprs, axis=0)
    tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
    tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
    ax.fill_between(
        mean_fpr,
        tprs_lower,
        tprs_upper,
        color="grey",
        alpha=0.2,
        label=r"$\pm$ 1 std. dev.",
    )

    ax.set(
        xlim=[-0.05, 1.05],
        ylim=[-0.05, 1.05],
        title="ROC Baseline",
    )
    ax.legend(loc="lower right", fontsize=3)
    date = datetime.now().strftime('%Y%m%d-%H:%M')
    pred_level = 'subjectpred' if BATCH_SUBJECTS else 'textpred'
    plt.savefig(f"roc_baseline_{pred_level}_{date}.png", bbox_inches='tight', dpi=500)


    final_scores = np.insert(final_scores, 0,  np.mean(aucs), axis=0)
    final_scores_std = np.insert(final_scores_std, 0, np.std(aucs), axis=0)
    out_str = ""
    with open(f"baseline_scores_{pred_level}.txt", 'w') as f:
        for i in range(len(final_scores)):
            out_str += f"${round(final_scores[i],2):1.2f}\db{{{round(final_scores_std[i],2):1.2f}}}$"
            if i < len(final_scores)-1:
                out_str += " & "
            else:
                out_str += " \\\\ "
        f.write(out_str)
