#!/bin/bash
# 서버에서 실행할 vLLM 환경 셋업 스크립트
set -e
cd ~

echo "=== Step 1: uv 설치 (있으면 건너뜀) ==="
if ! [ -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
echo "uv version: $(uv --version)"

echo ""
echo "=== Step 2: venv 생성 ==="
mkdir -p ~/.venvs
if [ ! -f ~/.venvs/openschool/bin/python ]; then
    rm -rf ~/.venvs/openschool
    uv venv ~/.venvs/openschool --python 3.10
fi
source ~/.venvs/openschool/bin/activate
echo "Python: $(which python) $(python --version)"

echo ""
echo "=== Step 3: vLLM 설치 ==="
if python -c "import vllm" 2>/dev/null; then
    echo "✅ vLLM 이미 설치됨: $(python -c 'import vllm; print(vllm.__version__)')"
else
    echo "→ vLLM 설치 중 (5-15분)..."
    uv pip install vllm 2>&1 | tail -15
fi

echo ""
echo "=== Step 4: 확인 ==="
python -c "import vllm, torch; print('vllm:', vllm.__version__); print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'devices:', torch.cuda.device_count())"

echo ""
echo "✅ 셋업 완료"
