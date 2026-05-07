import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def test_custom_queries():
    print("Loading our new distilled reranker model...\n")
    model_path = "output/distilled_model/best"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    # 构造几个模型绝对没见过的“极其刁钻的长尾/口语化电商场景”
    test_cases = [
        {
            "query": "适合送给刚考上大学的弟弟的数码礼物",
            "titles": [
                "Apple iPad Pro 11英寸 M4芯片 终极学习利器",           # 极度相关 (高分)
                "Switch OLED 塞尔达传说王国之泪 限定版",                 # 比较相关 (中偏高)
                "【中年男士精选】飞利浦电动剃须刀 剃须无残留",            # 毫不相关 (0分)
                "适合送给新婚妻子的浪漫玫瑰金手链 施华洛世奇"             # 完全偏离 (0分)
            ]
        },
        {
            "query": "东北冬天户外保暖抗寒穿的裤子 加绒加厚",
            "titles": [
                "极寒地带必备！零下30度防风防水加厚羊羔绒冲锋裤 男冬季款", # 极度相关 (高分)
                "南极人 纯棉加薄绒秋裤 内搭保暖修身",                    # 勉强相关但不抗寒 (低分)
                "夏季薄款冰丝长裤 户外速干透气滑板裤",                    # 致命错误 (0分)
            ]
        }
    ]

    for i, case in enumerate(test_cases):
        print(f"==============================")
        print(f"Test Case {i+1} | Query: [{case['query']}]")
        print("------------------------------")
        
        # 批量进行量化推理
        encoding = tokenizer(
            [case['query']] * len(case['titles']), 
            case['titles'], 
            padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            logits = model(**encoding).logits.squeeze(-1)
            scores = torch.sigmoid(logits).cpu().numpy()
            
        # 打包排序并打印
        results = sorted(zip(case['titles'], scores), key=lambda x: x[1], reverse=True)
        for rank, (title, score) in enumerate(results):
            print(f"[Rank {rank+1}] Score: {score:.4f} | Product: {title}")
    
    print("\nTest Finished! Not a hallucination!")

if __name__ == "__main__":
    test_custom_queries()
