import os
import json
from tqdm import tqdm
from keypoint_metrics import KEYPOINT_METRICS

def evaluate_keypoints(data_folder, gt_filename='queries.jsonl'):
    """
    评估指定数据文件夹中的结果文件
    
    参数:
        data_folder: 包含gt文件和结果文件的数据文件夹路径
        gt_filename: ground truth文件名(默认为queries.jsonl)
    """
    # 初始化评估器
    evaluator = KEYPOINT_METRICS(
        use_openai=True,
        model='deepseek-chat'
    )

    # 构建完整的gt文件路径
    gt_file = r'E:\STUDY\4.liwei\exp\resp\new\queries.jsonl'  # 假设这是固定的gt文件

    # 读取ground truth数据集
    my_dataset = []
    with open(gt_file, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
        f.seek(0)
        for line in tqdm(f, total=total_lines, desc="加载GT数据集"):
            item = json.loads(line)
            my_dataset.append(item)

    # 创建结果目录
    result_folder = os.path.join(data_folder, 'eval_results')
    os.makedirs(result_folder, exist_ok=True)

    # 获取数据文件夹下所有json文件(排除gt文件)
    resp_files = [
        f for f in os.listdir(data_folder) 
        if f.endswith('.json') and f != gt_filename
    ]

    # 如果没有找到结果文件
    if not resp_files:
        print(f"警告: 在文件夹 {data_folder} 中未找到任何结果文件(.json)")
        return

    # 定义统一的txt结果文件路径
    txt_result_file = r'E:/STUDY/4.liwei/exp/resp/new/7/all_results.txt'

    # 处理每个resp文件
    for resp_file in resp_files:
        print(f"\n正在处理文件: {resp_file}")
        
        # 构建完整文件路径
        resp_filepath = os.path.join(data_folder, resp_file)
        
        # 读取resp文件
        with open(resp_filepath, 'r', encoding='utf-8') as f:
            resp = json.load(f)
        
        results = []
        
        # 评估每个样本
        for i in tqdm(range(len(resp)), desc="评估中"):
            now_resp = resp[i]
            now_data = my_dataset[i]
            
            doc = {
                "query": {"content": now_data['query']['content']},
                "prediction": {"content": now_resp['resp']},
                "ground_truth": {"keypoints": now_data['ground_truth']['keypoints']}
            }
            
            result = evaluator(doc, None, None, "zh")
            results.append(result)
        
        # 汇总结果
        def aggregate_results(results):
            total = len(results)
            avg_completeness = sum(r["completeness"] for r in results) / total
            avg_hallucination = sum(r["hallucination"] for r in results) / total
            avg_irrelevance = sum(r["irrelevance"] for r in results) / total
            
            return {
                "avg_completeness": avg_completeness,
                "avg_hallucination": avg_hallucination,
                "avg_irrelevance": avg_irrelevance,
                "total_samples": total,
                "detailed_results": results  # 包含详细结果
            }
        
        summary = aggregate_results(results)
        
        # 打印结果
        print(f"""
汇总结果 ({resp_file}):
- 平均完整性: {summary['avg_completeness']:.2%}
- 平均幻觉率: {summary['avg_hallucination']:.2%}
- 平均无关性: {summary['avg_irrelevance']:.2%}
- 总样本数: {summary['total_samples']}
""")
        
        # 将结果追加保存到txt文件中
        with open(txt_result_file, 'a', encoding='utf-8') as f:
            f.write(f"\n\n=== 文件: {resp_file} ===\n")
            f.write(f"平均完整性: {summary['avg_completeness']:.2%}\n")
            f.write(f"平均幻觉率: {summary['avg_hallucination']:.2%}\n")
            f.write(f"平均无关性: {summary['avg_irrelevance']:.2%}\n")
            f.write(f"总样本数: {summary['total_samples']}\n\n\n\n")
        
        print(f"结果已追加保存到: {txt_result_file}")

    print("\n所有文件处理完成！")

# 使用示例
if __name__ == "__main__":
    # 可以在这里指定数据文件夹路径
    data_folder = r"E:\STUDY\4.liwei\exp\resp\new\7"  # 替换为你的实际路径
    evaluate_keypoints(data_folder)