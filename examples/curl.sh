#!/bin/bash
# curl.sh - curl 调用示例

# 配置
BASE_URL=${BASE_URL:-http://localhost:8000}
IMAGE=${IMAGE:-test.png}
PROMPT=${PROMPT:-"请准确识别图片中的所有文字"}

echo "=== 单图识别 ==="
echo "URL: $BASE_URL/v1/chat/completions"
echo "Image: $IMAGE"
echo

# 1) 健康检查
echo "1. 健康检查"
curl -s "$BASE_URL/health" | python3 -m json.tool
echo

# 2) 单图识别（本地文件路径）
echo "2. 单图识别"
curl -s -X POST "$BASE_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"unlimited-ocr\",
    \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}],
    \"image\": \"$IMAGE\",
    \"temperature\": 0.0
  }" | python3 -m json.tool
echo

# 3) 批量识别
echo "3. 批量识别"
curl -s -X POST "$BASE_URL/v1/ocr/multi" \
  -H "Content-Type: application/json" \
  -d "{
    \"images\": [\"img1.png\", \"img2.jpg\", \"img3.png\"],
    \"prompt\": \"$PROMPT\"
  }" | python3 -m json.tool
