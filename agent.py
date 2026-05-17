import json
import os
import time
import urllib.request
import urllib.parse
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

load_dotenv()

# ===== LLM 初始化（DeepSeek） =====
llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    temperature=0.7,
)

COMFYUI_URL = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188")
CHECKPOINT = "ReVAnimated_v122_V122.safetensors"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== State 定义 =====
class StoryboardState(TypedDict):
    outline: str
    scenes: List[dict]      # [{index, description, character, action, setting}]
    prompts: List[str]      # 英文生图提示词
    image_paths: List[str]  # 生成的图片路径

# ===== Node 1: 大纲拆分为分镜 =====
def split_to_scenes(state: StoryboardState) -> StoryboardState:
    print("🎬 正在拆分分镜...")
    response = llm.invoke(f"""
你是一个专业的短剧分镜师。请将以下故事大纲拆分为3个分镜场景。

大纲：{state['outline']}

请严格按照以下JSON格式输出，不要有任何其他文字：
[
  {{
    "index": 1,
    "description": "场景简述",
    "character": "主要角色外貌描述",
    "action": "角色动作",
    "setting": "场景环境"
  }},
  ...
]
""")
    text = response.content.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    scenes = json.loads(text.strip())
    print(f"✅ 拆分完成，共 {len(scenes)} 个分镜")
    return {**state, "scenes": scenes}

# ===== Node 2: 分镜转英文生图提示词 =====
def generate_prompts(state: StoryboardState) -> StoryboardState:
    print("✍️  正在生成提示词...")
    prompts = []
    for scene in state["scenes"]:
        response = llm.invoke(f"""
将以下分镜描述转换为适合Stable Diffusion的英文提示词。

角色：{scene['character']}
动作：{scene['action']}
场景：{scene['setting']}

要求：
- 只输出英文提示词，不要任何解释
- 包含画面质量词：masterpiece, best quality, highly detailed
- 控制在80个词以内
""")
        prompt = response.content.strip()
        prompts.append(prompt)
        print(f"  分镜{scene['index']}: {prompt[:50]}...")
    return {**state, "prompts": prompts}

# ===== Node 3: 调用ComfyUI生图（含重试机制） =====
def generate_images(state: StoryboardState) -> StoryboardState:
    print("🖼️  正在生成图片...")
    image_paths = []
    MAX_RETRIES = 3
    TIMEOUT = 60  # 单张图片最长等待秒数

    for i, prompt in enumerate(state["prompts"]):
        success = False
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                print(f"  生成分镜{i+1}（第{attempt}次尝试）...")
                workflow = {
                    "3": {
                        "inputs": {
                            "seed": int(time.time()) + i,
                            "steps": 20,
                            "cfg": 7,
                            "sampler_name": "euler",
                            "scheduler": "normal",
                            "denoise": 1,
                            "model": ["4", 0],
                            "positive": ["6", 0],
                            "negative": ["7", 0],
                            "latent_image": ["5", 0]
                        },
                        "class_type": "KSampler"
                    },
                    "4": {
                        "inputs": {"ckpt_name": CHECKPOINT},
                        "class_type": "CheckpointLoaderSimple"
                    },
                    "5": {
                        "inputs": {"width": 512, "height": 768, "batch_size": 1},
                        "class_type": "EmptyLatentImage"
                    },
                    "6": {
                        "inputs": {"text": prompt, "clip": ["4", 1]},
                        "class_type": "CLIPTextEncode"
                    },
                    "7": {
                        "inputs": {
                            "text": "nsfw, lowres, bad anatomy, bad hands, text, error, blurry",
                            "clip": ["4", 1]
                        },
                        "class_type": "CLIPTextEncode"
                    },
                    "8": {
                        "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
                        "class_type": "VAEDecode"
                    },
                    "9": {
                        "inputs": {
                            "filename_prefix": f"storyboard_{i+1}",
                            "images": ["8", 0]
                        },
                        "class_type": "SaveImage"
                    }
                }

                # 提交任务
                data = json.dumps({"prompt": workflow}).encode("utf-8")
                req = urllib.request.Request(
                    f"{COMFYUI_URL}/prompt", data=data,
                    headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    result = json.loads(resp.read())
                prompt_id = result["prompt_id"]

                # 等待完成，最长等TIMEOUT秒
                elapsed = 0
                while elapsed < TIMEOUT:
                    time.sleep(2)
                    elapsed += 2
                    with urllib.request.urlopen(
                        f"{COMFYUI_URL}/history/{prompt_id}", timeout=10
                    ) as resp:
                        history = json.loads(resp.read())

                    if prompt_id not in history:
                        continue

                    outputs = history[prompt_id]["outputs"]
                    found = False
                    for node_id, node_output in outputs.items():
                        if "images" in node_output:
                            img_info = node_output["images"][0]
                            img_path = os.path.join(OUTPUT_DIR, img_info["filename"])
                            img_url = (
                                f"{COMFYUI_URL}/view"
                                f"?filename={urllib.parse.quote(img_info['filename'])}"
                                f"&subfolder={img_info.get('subfolder', '')}"
                                f"&type=output"
                            )
                            urllib.request.urlretrieve(img_url, img_path)
                            image_paths.append(img_path)
                            print(f"  ✅ 分镜{i+1} 图片已保存: {img_path}")
                            found = True
                            success = True
                            break
                    if found:
                        break

                if not success and elapsed >= TIMEOUT:
                    raise TimeoutError(f"分镜{i+1}生成超时（>{TIMEOUT}s）")

            except Exception as e:
                print(f"  ⚠️  分镜{i+1} 第{attempt}次失败: {e}")
                if attempt < MAX_RETRIES:
                    print(f"  🔄 等待3秒后重试...")
                    time.sleep(3)
                else:
                    print(f"  ❌ 分镜{i+1} 重试{MAX_RETRIES}次后仍失败，跳过")
                    image_paths.append("生成失败")

            if success:
                break

    return {**state, "image_paths": image_paths}
# ===== Node 4: 汇总输出分镜文档 =====
def export_document(state: StoryboardState) -> StoryboardState:
    print("📄 正在生成分镜文档...")
    doc_path = os.path.join(OUTPUT_DIR, "storyboard.md")
    with open(doc_path, "w", encoding="utf-8") as f:
        f.write(f"# 分镜脚本\n\n")
        f.write(f"**故事大纲：** {state['outline']}\n\n---\n\n")
        for i, scene in enumerate(state["scenes"]):
            f.write(f"## 分镜 {scene['index']}\n\n")
            f.write(f"**场景描述：** {scene['description']}\n\n")
            f.write(f"**角色：** {scene['character']}\n\n")
            f.write(f"**动作：** {scene['action']}\n\n")
            f.write(f"**场景：** {scene['setting']}\n\n")
            f.write(f"**生图提示词：** `{state['prompts'][i]}`\n\n")
            if i < len(state["image_paths"]):
                f.write(f"**参考图：** {state['image_paths'][i]}\n\n")
            f.write("---\n\n")
    print(f"✅ 文档已保存: {doc_path}")
    return state

# ===== 构建 LangGraph =====
graph = StateGraph(StoryboardState)
graph.add_node("split_to_scenes", split_to_scenes)
graph.add_node("generate_prompts", generate_prompts)
graph.add_node("generate_images", generate_images)
graph.add_node("export_document", export_document)

graph.set_entry_point("split_to_scenes")
graph.add_edge("split_to_scenes", "generate_prompts")
graph.add_edge("generate_prompts", "generate_images")
graph.add_edge("generate_images", "export_document")
graph.add_edge("export_document", END)

app = graph.compile()

# ===== 运行 =====
if __name__ == "__main__":
    outline = input("请输入故事大纲：\n> ")
    print("\n🚀 开始生成分镜...\n")
    result = app.invoke({"outline": outline, "scenes": [], "prompts": [], "image_paths": []})
    print(f"\n🎉 完成！共生成 {len(result['image_paths'])} 张分镜图")
    print(f"📁 输出目录：{os.path.abspath(OUTPUT_DIR)}")