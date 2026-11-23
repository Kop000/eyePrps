import pandas as pd

def split_excel_sheets(input_file_path, output_dir):
    """
    把xlsx文件中的前5个子表格分别拆出来作为独立的新表格
    
    :param input_file_path: 输入的xlsx文件路径
    :param output_dir: 输出新表格的目录
    """
    try:
        # 读取Excel文件
        xls = pd.ExcelFile(input_file_path)
        
        # 获取所有表名
        sheet_names = xls.sheet_names
        
        # 只处理前5个表
        sheet_names = sheet_names[:5]
        
        # 遍历每个表名
        for sheet_name in sheet_names:
            # 读取当前工作表的数据
            df = xls.parse(sheet_name)
            # 生成输出文件路径
            output_file_path = f"{output_dir}/{sheet_name}.xlsx"
            
            # 将数据保存为新的Excel文件
            df.to_excel(output_file_path, index=False, sheet_name=sheet_name)
            
        print("前5个表格拆分完成！")
    except Exception as e:
        print(f"处理文件时出错: {e}")

# 使用示例
if __name__ == "__main__":
    input_file = "data\L1_Adult_Eyetracking.xlsx"  # 替换为实际的输入文件路径
    output_directory = "data"  # 替换为实际的输出目录
    split_excel_sheets(input_file, output_directory)
