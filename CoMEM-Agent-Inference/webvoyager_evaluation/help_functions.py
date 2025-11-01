import json
import os

def organize_related_queries(html_folder):
    with open(os.path.join(html_folder, f"/home/wenyi/CoMEM-Agent/CoMEM-Agent-Inference/results/webvoyager/qwen2.5-vl/test/test/generate_related_queries_template.json"), "r") as f:
        related_queries = json.load(f)
    os.makedirs(os.path.join(html_folder, "related_queries_level1_V2"), exist_ok=True)
    for task_id, items in related_queries.items():
        for idx, item in enumerate(items):
            step = item["step"]
            url = item["url"]
            generated_queries = item["queries"]
            for query_idx, query in enumerate(generated_queries):
                query_id = f"{task_id}-{idx}-{query_idx}"
                query_file = os.path.join(html_folder, "related_queries_level1_V2", f"{query_id}.json")
                with open(query_file, "w", encoding="utf-8") as f:
                    json.dump({"intent": query, "task_id": task_id, "start_url": url, "site": ["generated_level1"]}, f, indent=4)
        
if __name__ == "__main__":
    html_folder = "/home/wenyi/CoMEM-Agent/CoMEM-Agent-Inference/results/webvoyager/qwen2.5-vl/test/test"
    organize_related_queries(html_folder)