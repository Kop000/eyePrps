import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import logging
import os

logger = logging.getLogger(__name__)


def generate_correlation_heatmap(grouped_df, config, filename_prefix):
    """
    生成预测概率与L2数据所有列的相关性分析和热力图
    
    Args:
        grouped_df: 包含每个受试者平均预测概率的DataFrame
        config: 配置对象
        filename_prefix: 输出文件前缀
    
    Returns:
        dict: 相关性分析结果
    """
    try:
        # 1. 加载L2数据
        logger.info("Loading L2 data...")
        sheet2_data = pd.read_excel("./data/L2/L2_Adult_eyetracking_split.xlsx", sheet_name="Sheet2", engine='openpyxl')
        sheet2_data = sheet2_data.rename(columns={"ID": "subj"})
        sheet2_data["subj"] = sheet2_data["subj"] + 52
        sheet2_data['Gender'] = sheet2_data['Gender'].map({'F': 2, 'M': 1})
        
        # 2. 合并预测概率和L2数据
        logger.info("Merging prediction probabilities with L2 data...")
        # 重命名Subject列为subj以便合并
        merged_data = grouped_df.rename(columns={'Subject': 'subj'}).merge(sheet2_data, on="subj", how="inner")
        
        if merged_data.empty:
            logger.warning("No matching subjects found between prediction data and L2 data")
            return {}
        
        logger.info(f"Successfully merged data for {len(merged_data)} subjects")
        
        # 3. 提取概率列和L2特征列
        prob_cols = [col for col in merged_data.columns if col.startswith('Prob_Class_')]
        l2_cols = [col for col in sheet2_data.columns if col not in ['subj']]
        
        logger.info(f"Found {len(prob_cols)} probability columns: {prob_cols}")
        logger.info(f"Found {len(l2_cols)} L2 columns: {l2_cols}")
        
        # 4. 计算相关性矩阵
        logger.info("Calculating correlation matrix...")
        correlation_matrix = pd.DataFrame(index=prob_cols, columns=l2_cols)
        pvalue_matrix = pd.DataFrame(index=prob_cols, columns=l2_cols)
        
        for prob_col in prob_cols:
            for l2_col in l2_cols:
                # 移除缺失值
                valid_data = merged_data[[prob_col, l2_col]].dropna()
                if len(valid_data) > 1:
                    # 计算皮尔逊相关系数和p值
                    corr_coef, p_value = pearsonr(valid_data[prob_col], valid_data[l2_col])
                    correlation_matrix.loc[prob_col, l2_col] = corr_coef
                    pvalue_matrix.loc[prob_col, l2_col] = p_value
                else:
                    correlation_matrix.loc[prob_col, l2_col] = np.nan
                    pvalue_matrix.loc[prob_col, l2_col] = np.nan
        
        # 转换为数值类型
        correlation_matrix = correlation_matrix.astype(float)
        pvalue_matrix = pvalue_matrix.astype(float)
        
        # 5. 生成热力图
        logger.info("Generating correlation heatmap...")
        plt.figure(figsize=(max(12, len(l2_cols)*0.8), max(8, len(prob_cols)*0.6)))
        
        # 创建mask来隐藏不显著的相关性（p > 0.05）
        mask = pvalue_matrix > 0.05
        
        sns.heatmap(
            correlation_matrix, 
            annot=True, 
            cmap='RdBu_r', 
            center=0,
            fmt=".2f",
            mask=mask,
            cbar_kws={'label': 'Correlation Coefficient'}
        )
        
        plt.title(f'Correlation Heatmap: Prediction Probabilities vs L2 Features\n(Only significant correlations p < 0.05 shown)')
        plt.tight_layout()
        
        # 保存热力图
        heatmap_filename = f"{filename_prefix}_heatmap.png"
        plt.savefig(heatmap_filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        # 6. 生成详细的相关性报告
        logger.info("Generating detailed correlation report...")
        
        # 找出显著的相关性对
        significant_correlations = []
        for prob_col in prob_cols:
            for l2_col in l2_cols:
                if not np.isnan(correlation_matrix.loc[prob_col, l2_col]) and pvalue_matrix.loc[prob_col, l2_col] < 0.05:
                    significant_correlations.append({
                        'Probability_Column': prob_col,
                        'L2_Column': l2_col,
                        'Correlation_Coefficient': correlation_matrix.loc[prob_col, l2_col],
                        'P_Value': pvalue_matrix.loc[prob_col, l2_col],
                        'Absolute_Correlation': abs(correlation_matrix.loc[prob_col, l2_col])
                    })
        
        # 按相关性绝对值排序
        significant_correlations.sort(key=lambda x: x['Absolute_Correlation'], reverse=True)
        
        # 保存相关性结果到Excel
        report_filename = f"{filename_prefix}_correlation_report.xlsx"
        with pd.ExcelWriter(report_filename, engine='openpyxl') as writer:
            # Sheet1: 完整相关性矩阵
            correlation_matrix.to_excel(writer, sheet_name='Correlation_Matrix')
            
            # Sheet2: p值矩阵
            pvalue_matrix.to_excel(writer, sheet_name='PValue_Matrix')
            
            # Sheet3: 显著相关性列表
            if significant_correlations:
                sig_df = pd.DataFrame(significant_correlations)
                sig_df.to_excel(writer, sheet_name='Significant_Correlations', index=False)
            else:
                pd.DataFrame({'Message': ['No significant correlations found (p < 0.05)']}).to_excel(
                    writer, sheet_name='Significant_Correlations', index=False
                )
            
            # Sheet4: 合并数据（用于进一步分析）
            merged_data.to_excel(writer, sheet_name='Merged_Data', index=False)
        
        logger.info(f"Correlation heatmap saved to: {heatmap_filename}")
        logger.info(f"Detailed correlation report saved to: {report_filename}")
        
        # 7. 输出统计摘要
        total_pairs = len(prob_cols) * len(l2_cols)
        significant_pairs = len(significant_correlations)
        
        logger.info(f"Correlation Analysis Summary:")
        logger.info(f"  Total correlation pairs analyzed: {total_pairs}")
        logger.info(f"  Significant correlations (p < 0.05): {significant_pairs} ({significant_pairs/total_pairs*100:.1f}%)")
        
        if significant_correlations:
            logger.info(f"  Top 5 strongest correlations:")
            for i, corr in enumerate(significant_correlations[:5]):
                logger.info(f"    {i+1}. {corr['Probability_Column']} vs {corr['L2_Column']}: r = {corr['Correlation_Coefficient']:.3f}, p = {corr['P_Value']:.4f}")
        
        return {
            'correlation_matrix': correlation_matrix,
            'pvalue_matrix': pvalue_matrix,
            'significant_correlations': significant_correlations,
            'merged_data_shape': merged_data.shape,
            'heatmap_file': heatmap_filename,
            'report_file': report_filename
        }
        
    except Exception as e:
        logger.error(f"Error in correlation analysis: {e}")
        return {}


def analyze_prediction_probability_correlations(prediction_results, config, model_name, wordvectors, timestamp, output_dir=None):
    """
    分析预测概率与L2数据的相关性
    
    Args:
        prediction_results: 预测结果列表
        config: 配置对象
        model_name: 模型名称
        wordvectors: 词向量类型
        timestamp: 时间戳
    
    Returns:
        dict: 相关性分析结果
    """
    if not config.L2:
        logger.info("L2 data analysis is disabled in config")
        return {}
    
    # 准备数据
    all_data_rows = []
    for record in prediction_results:
        row = {
            'Subject': record['subject'],
            'Fold': record['fold'],
            'True_Label': record['true_label'],
            'Predicted_Label': record['predicted_label']
        }
        # 添加每个类别的概率
        for i, prob in enumerate(record['probabilities']):
            row[f'Prob_Class_{i}'] = prob
        all_data_rows.append(row)
    
    df_all = pd.DataFrame(all_data_rows)
    
    # 准备每个subject的平均概率
    grouped = df_all.groupby('Subject').agg({
        'True_Label': 'first',
        'Predicted_Label': 'first',
        **{f'Prob_Class_{i}': 'mean' for i in range(len([col for col in df_all.columns if col.startswith('Prob_Class_')]))}
    }).reset_index()
    
    # 重新计算每个subject的预测标签（使用投票机制）
    for subj in grouped['Subject']:
        subj_data = df_all[df_all['Subject'] == subj]
        vote_counts = subj_data['Predicted_Label'].value_counts()
        final_pred_label = vote_counts.index[0]
        grouped.loc[grouped['Subject'] == subj, 'Predicted_Label'] = final_pred_label
    
    # 生成相关性分析
    filename_prefix = f"correlation_analysis_{model_name}_{wordvectors}_{timestamp}"
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        filename_prefix = os.path.join(output_dir, filename_prefix)
    return generate_correlation_heatmap(grouped, config, filename_prefix)
