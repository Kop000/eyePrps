import pandas as pd
import re

def construct_stimuli_info(input_file, output_file):
    """
    构造 stimuli_info 表格
    """
    # 读取文章内容
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    # 手动分割，因为你的文件格式是标题+内容+标题+内容...
    lines = content.split('\n')
    known_titles = ['mars', 'Supertanker', 'Math', 'GPS', 'Electric Circuit']
    text_blocks = []
    
    current_title = None
    current_content = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # 检查是否是标题行
        if line in known_titles:
            # 如果已经有内容，保存前一个文本块
            if current_title and current_content:
                text_blocks.append(f"{current_title}\n{' '.join(current_content)}")
            
            # 开始新的文本块
            current_title = line
            current_content = []
        else:
            # 这是内容行
            if current_title:
                current_content.append(line)
    
    # 添加最后一个文本块
    if current_title and current_content:
        text_blocks.append(f"{current_title}\n{' '.join(current_content)}")
    
    print(f"找到 {len(text_blocks)} 个文本块")
    for i, block in enumerate(text_blocks, 1):
        title = block.split('\n')[0]
        print(f"Text {i}: {title}")
    
    data = []
    
    for text_id, text_block in enumerate(text_blocks, 1):
        lines = text_block.strip().split('\n')
        if len(lines) < 2:
            print(f"跳过文本 {text_id}: 行数不足")
            continue
            
        title = lines[0]  # 标题
        content_text = lines[1]  # 正文内容
        
        print(f"\nProcessing Text {text_id}: {title}")
        print(f"内容长度: {len(content_text)} 字符")
        
        # 改进的句子分割逻辑 - 避免将U.S.中的点当作句子结尾
        sentences = []
        current_sentence = ""
        
        i = 0
        while i < len(content_text):
            char = content_text[i]
            current_sentence += char
            
            # 检查是否是句子结尾（.或?）
            if char in '.?':
                # 检查是否是U.S.中的点
                if (i >= 3 and 
                    content_text[i-3:i] == 'U.S'):
                    # 这是U.S.中的点，不分割句子
                    pass
                else:
                    # 这是正常的句子结尾，进行分割
                    sentences.append(current_sentence.strip())
                    current_sentence = ""
            i += 1
        
        # 添加最后一个句子（如果有）
        if current_sentence.strip():
            sentences.append(current_sentence.strip())
        
        # 过滤空句子
        sentences = [s for s in sentences if s.strip()]
        
        print(f"文本 {text_id} 分割出 {len(sentences)} 个句子")
        
        # 显示所有句子用于调试
        for i, sent in enumerate(sentences, 1):
            print(f"  句子 {i}: {sent[:80]}...")
        
        for sn, sentence in enumerate(sentences, 1):
            # 简化的单词分割逻辑 - 仅按空格分割，保留所有字符
            words = sentence.split()
            
            # 添加到数据中
            for wn, word in enumerate(words, 1):
                if word:
                    data.append({
                        'text_id': text_id,
                        'sn': sn,
                        'wn': wn,
                        'item': word
                    })
    
    print(f"\n总共处理了 {len(data)} 个词汇条目")
    
    # 创建DataFrame
    df = pd.DataFrame(data)
    
    # 保存为Excel文件
    df.to_excel(output_file, index=False)
    
    print(f"\n生成了 {len(df)} 行数据")
    print(f"文件已保存到: {output_file}")
    
    # 显示统计信息
    print("\n每个文本的句子数量:")
    for text_id in df['text_id'].unique():
        max_sn = df[df['text_id'] == text_id]['sn'].max()
        word_count = len(df[df['text_id'] == text_id])
        print(f"Text {text_id}: {max_sn} 个句子, {word_count} 个单词")
    
    print(f"\n最大句子编号: {df['sn'].max()}")
    
    # 验证特殊情况
    us_entries = df[df['item'] == 'U.S.']
    if not us_entries.empty:
        print(f"\n找到 {len(us_entries)} 个 'U.S.' 条目")
    
    return df

# 执行处理
if __name__ == "__main__":
    input_file = "./data/sente.txt"
    output_file = "./data/stimuli_info2.xlsx"
    
    df = construct_stimuli_info(input_file, output_file)