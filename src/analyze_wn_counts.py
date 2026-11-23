import pandas as pd
import os

# 设置中文字体支持
pd.set_option('display.unicode.east_asian_width', True)

# 定义要分析的被试ID列表
target_subjects = [10]

def analyze_and_compare_wn_counts(eyetracking_file, stimuli_file):
    """
    分析eyetracking.xlsx中特定被试的wn数量，并与stimuli_info2.xlsx进行对比
    
    :param eyetracking_file: eyetracking.xlsx文件路径
    :param stimuli_file: stimuli_info2.xlsx文件路径
    """
    try:
        # 1. 读取两个Excel文件
        print(f"正在读取文件: {eyetracking_file}")
        df_eyetracking = pd.read_excel(eyetracking_file)
        print(f"正在读取文件: {stimuli_file}")
        df_stimuli = pd.read_excel(stimuli_file)
        
        # 处理N.S.算作一个单词的情况，将N.S.替换为NS.以避免被分开计数
        def replace_ns(text):
            if isinstance(text, str):
                return text.replace('N.S.', 'NS.')
            return text

        df_eyetracking = df_eyetracking.applymap(replace_ns)
        df_stimuli = df_stimuli.applymap(replace_ns)
        
        # 2. 筛选目标被试数据
        df_target_subjects = df_eyetracking[df_eyetracking['subj'].isin(target_subjects)]
        
        # 3. 统计eyetracking中每个被试、text_id、sn的wn数目
        eyetracking_counts = df_target_subjects.groupby(['subj', 'text_id', 'sn']).size().reset_index(name='wn')
        
        # 4. 统计stimuli_info2中每个text_id、sn的wn数目
        stimuli_counts = df_stimuli.groupby(['text_id', 'sn']).size().reset_index(name='wn')
        
        # 5. 对比并找出异常值
        abnormal_values = []
        normal_counts = {subj: 0 for subj in target_subjects}
        
        # 遍历每个被试的数据进行对比
        for subj in target_subjects:
            subj_data = eyetracking_counts[eyetracking_counts['subj'] == subj]
            
            for _, row in subj_data.iterrows():
                text_id = row['text_id']
                sn = row['sn']
                eyetracking_wn_count = row['wn']
                
                # 在stimuli_info2中查找对应text_id和sn的wn数目
                stimuli_match = stimuli_counts[(stimuli_counts['text_id'] == text_id) & (stimuli_counts['sn'] == sn)]
                
                if stimuli_match.empty:
                    abnormal_values.append({
                        'subj': subj,
                        'text_id': text_id,
                        'sn': sn,
                        'eyetracking_wn_count': eyetracking_wn_count,
                        'stimuli_wn_count': 'Not Found'
                    })
                else:
                    stimuli_wn_count = stimuli_match.iloc[0]['wn']
                    if eyetracking_wn_count != stimuli_wn_count:
                        abnormal_values.append({
                            'subj': subj,
                            'text_id': text_id,
                            'sn': sn,
                            'eyetracking_wn_count': eyetracking_wn_count,
                            'stimuli_wn_count': stimuli_wn_count
                        })
                    else:
                        normal_counts[subj] += 1
        
        # 6. 输出结果
        if abnormal_values:
            print("\n发现异常值：")
            print("{:<10} {:<10} {:<10} {:<20} {:<20}".format(
                '被试ID', '文本ID', '句子ID', 'eyetracking中的wn数量', 'stimuli_info2中的wn数量'
            ))
            print("-" * 70)
            for abnormal in abnormal_values:
                print("{:<10} {:<10} {:<10} {:<20} {:<20}".format(
                    abnormal['subj'],
                    abnormal['text_id'],
                    abnormal['sn'],
                    abnormal['eyetracking_wn_count'],
                    abnormal['stimuli_wn_count']
                ))
        else:
            print("\n未发现异常值！")
            print("各被试下的统计值数目：")
            for subj, count in normal_counts.items():
                print(f"被试{subj}: {count} 个匹配项")
        
        return eyetracking_counts, stimuli_counts, abnormal_values, normal_counts
        
    except Exception as e:
        print(f"处理文件时出错: {e}")
        return None, None, None, None

# 主程序入口
if __name__ == "__main__":
    # 文件路径设置
    data_dir = "c:/Users/Lin/Desktop/eye_movement/data"
    eyetracking_file = os.path.join(data_dir, "eyetracking.xlsx")
    stimuli_file = os.path.join(data_dir, "stimuli_info2.xlsx")
    
    # 检查文件是否存在
    if not os.path.exists(eyetracking_file):
        print(f"错误：找不到文件 {eyetracking_file}")
    elif not os.path.exists(stimuli_file):
        print(f"错误：找不到文件 {stimuli_file}")
    else:
        # 执行分析和对比
        analyze_and_compare_wn_counts(eyetracking_file, stimuli_file)