#!/bin/bash
# CARLA RL-Frenet Trajectory Planning 환경 설정 스크립트
# Python 3.7 + CARLA 0.9.14 환경 구성

set -e  # 에러 발생시 중단

echo "=================================================="
echo "CARLA RL-Frenet 환경 설정을 시작합니다"
echo "=================================================="

# 1. Conda 가상환경 생성
ENV_NAME="carla_rl_py37"
echo ""
echo "[1/6] Python 3.7 가상환경 생성 중... (이름: $ENV_NAME)"

if conda env list | grep -q "^$ENV_NAME "; then
    echo "  - 기존 환경 발견. 삭제 후 재생성하시겠습니까? (y/N)"
    read -r response
    if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
        conda env remove -n $ENV_NAME -y
    else
        echo "  - 기존 환경을 사용합니다."
    fi
fi

if ! conda env list | grep -q "^$ENV_NAME "; then
    conda create -n $ENV_NAME python=3.7 -y
fi

echo ""
echo "[2/6] 가상환경 활성화"
eval "$(conda shell.bash hook)"
conda activate $ENV_NAME

echo "  - Python 버전: $(python --version)"

# 2. setuptools 설치 (CARLA egg 파일 설치에 필요)
echo ""
echo "[3/6] setuptools 설치"
pip install setuptools

# 3. CARLA Python API 설치
echo ""
echo "[4/6] CARLA 0.9.14 Python API 설치"
CARLA_EGG="/home/hyunchul/carla_simulator/PythonAPI/carla/dist/carla-0.9.14-py3.7-linux-x86_64.egg"

if [ -f "$CARLA_EGG" ]; then
    echo "  - CARLA egg 파일 찾음: $CARLA_EGG"
    # egg 파일을 PYTHONPATH에 추가 (site-packages에 심볼릭 링크 생성)
    SITE_PACKAGES=$(python -c "import site; print(site.getsitepackages()[0])")
    EGG_NAME=$(basename "$CARLA_EGG")

    if [ -f "$SITE_PACKAGES/$EGG_NAME" ]; then
        echo "  - CARLA가 이미 설치되어 있습니다. 건너뜁니다."
    else
        cp "$CARLA_EGG" "$SITE_PACKAGES/"
        echo "  - CARLA API를 $SITE_PACKAGES/ 에 복사했습니다"
    fi

    # .pth 파일 생성하여 egg를 Python path에 추가
    echo "$SITE_PACKAGES/$EGG_NAME" > "$SITE_PACKAGES/carla.pth"
    echo "  - CARLA API 설치 완료"
else
    echo "  - 오류: CARLA egg 파일을 찾을 수 없습니다: $CARLA_EGG"
    exit 1
fi

# 4. 프로젝트 의존성 설치
echo ""
echo "[5/6] 프로젝트 의존성 설치"
pip install --upgrade pip

# TensorFlow 1.14는 Python 3.7에서만 동작하며, protobuf 3.20.x 이하 필요
pip install "protobuf==3.20.3"
pip install tensorflow==1.14
pip install future numpy pygame pandas gitpython gym scipy joblib opencv-python matplotlib easydict pyyaml

# cloudpickle 버전 지정 (호환성)
pip install "cloudpickle>=0.5.5,<2.0"

# mpi4py는 MPI가 설치되어 있어야 함
echo "  - mpi4py 설치 시도 (MPI가 없으면 스킵)"
pip install mpi4py || echo "    경고: mpi4py 설치 실패 (MPI 미설치). TRPO 알고리즘 사용 불가"

# 5. Stable Baselines 설치
echo ""
echo "[6/6] Stable Baselines 설치"
cd agents/reinforcement_learning
pip install -e .
cd ../..

echo ""
echo "=================================================="
echo "환경 설정 완료!"
echo "=================================================="
echo ""
echo "다음 명령어로 환경을 활성화하세요:"
echo "  conda activate $ENV_NAME"
echo ""
echo "CARLA 서버 실행 (터미널 1):"
echo "  cd /home/hyunchul/carla_simulator"
echo "  ./CarlaUE4.sh -carla-server -fps=20 -world-port=2000 -windowed -ResX=1280 -ResY=720 -carla-no-hud -quality-level=Low"
echo ""
echo "학습 실행 (터미널 2):"
echo "  conda activate $ENV_NAME"
echo "  cd $(pwd)"
echo "  python3 run.py --cfg_file=tools/cfgs/config.yaml --agent_id=1 --env=CarlaGymEnv-v1"
echo ""
echo "테스트 실행 (사전 학습된 모델):"
echo "  python3 run.py --agent_id=1 --env=CarlaGymEnv-v1 --test"
echo ""
