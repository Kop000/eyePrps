import pandas as pd
import os

def split_recording_session_label(file_path):
    """
    读取Excel文件并分割RECORDING_SESSION_LABEL列
    
    参数:
        file_path (str): Excel文件路径
        
    返回:
        pandas.DataFrame: 包含新增列的数据框
    """
    # 读取Excel文件
    df = pd.read_excel(file_path)
    
    # 检查RECORDING_SESSION_LABEL列是否存在
    if 'RECORDING_SESSION_LABEL' not in df.columns:
        raise ValueError("Excel文件中未找到RECORDING_SESSION_LABEL列")
    
    # 分割RECORDING_SESSION_LABEL列
    def parse_session_label(label):
        """
        解析RECORDING_SESSION_LABEL格式：S2003_1
        
        返回:
            tuple: (subj, text_id, project, unknown)
        """
        if pd.isna(label):
            return None, None, None, None
            
        label_str = str(label)
        
        # 分割下划线
        parts = label_str.split('_')
        if len(parts) != 2:
            return None, None, None, None
            
        # 提取S后面的部分和_后面的部分
        s_part = parts[0]  # S2003
        text_part = parts[1]  # 1
        
        # 提取project (S之后的第一位数字)
        if len(s_part) > 1 and s_part[0] == 'S':
            project = s_part[1] if len(s_part) > 1 else None
            # 提取unknown (S之后的第二位数字)
            unknown = s_part[2] if len(s_part) > 2 else None
            # 提取subj (0之后的数字，即S后面的所有数字)
            subj = s_part[1:] if len(s_part) > 1 else None
        else:
            project = None
            unknown = None
            subj = None
            
        # text_id就是_后面的数字
        text_id = text_part
        
        return subj, text_id, project, unknown
    
    # 应用解析函数
    parsed_data = df['RECORDING_SESSION_LABEL'].apply(parse_session_label)
    
    # 创建新列
    df['subj'] = [item[0] for item in parsed_data]
    df['text_id'] = [item[1] for item in parsed_data]
    df['project'] = [item[2] for item in parsed_data]
    df['unknown'] = [item[3] for item in parsed_data]
    
    return df

def main():
    """主函数，执行数据分割操作"""
    # 文件路径
    file_path = "/Users/lin/Documents/eye_movement/data/L2/L2_Adult_eyetracking.xlsx"
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"错误：文件 {file_path} 不存在")
        return
    
    try:
        # 执行数据分割
        result_df = split_recording_session_label(file_path)
        
        # 显示结果信息
        print(f"成功读取文件: {file_path}")
        print(f"数据形状: {result_df.shape}")
        print("\n新增的列:")
        print(f"  - subj: {result_df['subj'].unique()[:5]}...")
        print(f"  - text_id: {result_df['text_id'].unique()[:5]}...")
        print(f"  - project: {result_df['project'].unique()}")
        print(f"  - unknown: {result_df['unknown'].unique()}")
        
        # 显示前几行数据
        print("\n前5行数据（包含新增列）:")
        print(result_df[['RECORDING_SESSION_LABEL', 'subj', 'text_id', 'project', 'unknown']].head())
        
        # 保存结果到新文件（可选）
        output_path = "/Users/lin/Documents/eye_movement/data/L2/L2_Adult_eyetracking_split.xlsx"
        result_df.to_excel(output_path, index=False)
        print(f"\n结果已保存到: {output_path}")
        
    except Exception as e:
        print(f"处理文件时出错: {e}")

if __name__ == "__main__":
    main()