import json
from tqdm import tqdm
from pathlib import Path
from keypoint_thinking import chain
import time


def evaluate_responses(data_dir, gt_file=r'E:\STUDY\4.liwei\exp\resp\new\queries.jsonl'):
    """
    评估指定目录下的所有响应文件，并将结果保存到单个txt文件中
    
    参数:
        data_dir: 包含响应文件的目录路径
        gt_file: ground truth文件路径
    """
    # 加载数据集
    my_dataset = []
    with open(gt_file, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
        f.seek(0)
        for line in tqdm(f, total=total_lines, desc="加载数据集"):
            item = json.loads(line)
            my_dataset.append(item)

    # 获取所有JSON文件(排除queries.jsonl和结果文件)
    resp_files = [f for f in Path(data_dir).glob('*.json') 
                 if f.name != 'queries.jsonl' and not f.name.startswith('eval_')]

    if not resp_files:
        print(f"警告: 在目录 {data_dir} 中未找到任何响应文件(.json)")
        return

    # 创建汇总文件
    summary_file = Path(data_dir) / "evaluation_summary.txt"
    
    with open(summary_file, 'w', encoding='utf-8') as summary_f:
        summary_f.write("=== 评估结果汇总 ===\n\n")
        
        # 处理每个响应文件
        for resp_file in resp_files:
            print(f"\n正在处理文件: {resp_file.name}")
            
            with open(resp_file, 'r', encoding='utf-8') as f:
                resp_data = json.load(f)
            
            file_results = []
            total_scores = {'问题聚焦度': 0, '引用准确性': 0, '关键点覆盖度': 0}
            count = 0
            
            # 评估每个响应
            for i in tqdm(range(min(150, len(resp_data))), desc="评估响应"):
                now_resp = resp_data[i]
                now_data = my_dataset[i]

                doc = {
                    "question": now_data['query']['content'],
                    "thinking": now_resp['think'],
                    "key_points": now_data['ground_truth']['keypoints'],
                    "ref": now_data['ground_truth']['references'],
                    "question_type": now_data['query']['query_type']
                }

                max_retries = 6  # 最大重试次数
                retry_delay = 10   # 每次重试的延迟（秒）

                for attempt in range(max_retries):
                    try:
                        temp = chain.invoke(doc)
                        evaluation = json.loads(temp.replace('，', ','))
                        break  # 成功则退出循环
                    except Exception as e:
                        print(f"Attempt {attempt + 1} failed: {e}")
                        if attempt < max_retries - 1:  # 不是最后一次重试，则等待
                            time.sleep(retry_delay)
                        else:
                            raise  # 所有重试失败后抛出异常
                
                # 累加各项分数
                for key in total_scores:
                    total_scores[key] += evaluation[key]['score']
                count += 1
                
                file_results.append(evaluation)

            count = count-1
            
            # 计算平均分数
            avg_scores = {key: (total_scores[key] / count * 100 if count > 0 else 0) 
                         for key in total_scores}
            
            # 写入汇总文件
            summary_f.write(f"=== 文件: {resp_file.name} ===\n")
            summary_f.write(f"- 平均问题聚焦度: {avg_scores['问题聚焦度']:.2f}%\n")
            summary_f.write(f"- 平均引用准确性: {avg_scores['引用准确性']:.2f}%\n")
            summary_f.write(f"- 平均关键点覆盖度: {avg_scores['关键点覆盖度']:.2f}%\n")
            summary_f.write(f"- 总样本数: {count}\n\n")
            
            # 控制台输出
            print(f"\n{resp_file.stem} 汇总结果:")
            print(f"- 平均问题聚焦度: {avg_scores['问题聚焦度']:.2f}%")
            print(f"- 平均引用准确性: {avg_scores['引用准确性']:.2f}%")
            print(f"- 平均关键点覆盖度: {avg_scores['关键点覆盖度']:.2f}%")
            print(f"- 总样本数: {count}")

    print(f"\n所有文件处理完成！汇总结果已保存到 {summary_file}")

# 使用示例
if __name__ == "__main__":
    data_directory = r"E:\STUDY\4.liwei\exp\resp\new\7"  # 替换为您的实际数据目录
    evaluate_responses(data_directory)