# CARLA 0.9.14 + Python 3.10 환경 설정 가이드

이 프로젝트를 CARLA 0.9.14 환경에서 실행하기 위한 설정 가이드입니다.

## 요구사항

- **CARLA Simulator 0.9.14** (설치됨: `/home/hyunchul/carla_simulator/`)
- **Python 3.7** (TensorFlow 1.14 호환성 필요)
- **Conda** (가상환경 관리)
- **시스템**: Ubuntu 18.04 이상

## 빠른 시작

### 1. 자동 설치 스크립트 실행

```bash
cd /home/hyunchul/carla_simulator/PythonAPI/RL-frenet-trajectory-planning-in-CARLA-master
./setup_env.sh
```

이 스크립트는 다음을 자동으로 수행합니다:
- Python 3.7 conda 가상환경 생성 (`carla_rl_py37`)
- CARLA 0.9.14 Python API 설치
- TensorFlow 1.14 및 모든 의존성 설치
- Stable Baselines (RL 알고리즘) 설치

### 2. 환경 활성화

```bash
conda activate carla_rl_py37
```

## 실행 방법

### 학습(Training) 모드

**터미널 1 - CARLA 서버 시작:**
```bash
cd /home/hyunchul/carla_simulator
./CarlaUE4.sh -carla-server -fps=20 -world-port=2000 -windowed -ResX=1280 -ResY=720 -carla-no-hud -quality-level=Low
```

**터미널 2 - RL 학습 시작:**
```bash
conda activate carla_rl_py37
cd /home/hyunchul/carla_simulator/PythonAPI/RL-frenet-trajectory-planning-in-CARLA-master
python3 run.py --cfg_file=tools/cfgs/config.yaml --agent_id=1 --env=CarlaGymEnv-v1
```

### 테스트(Test) 모드

사전 학습된 모델로 테스트:

**터미널 1 - CARLA 서버 시작** (위와 동일)

**터미널 2 - 테스트 실행:**
```bash
conda activate carla_rl_py37
cd /home/hyunchul/carla_simulator/PythonAPI/RL-frenet-trajectory-planning-in-CARLA-master
python3 run.py --agent_id=1 --env=CarlaGymEnv-v1 --test --play_mode=1
```

## 주요 매개변수

### run.py 인자

- `--cfg_file`: 설정 파일 경로 (기본: `tools/cfgs/config.yaml`)
- `--agent_id`: 에이전트 ID (로그 저장 폴더명)
- `--env`: Gym 환경 이름 (기본: `CarlaGymEnv-v1`)
- `--num_timesteps`: 학습 스텝 수 (기본: 1e7)
- `--play_mode`: 시각화 모드
  - `0`: 끔
  - `1`: 2D 시각화
  - `2`: 3D 시각화
- `--verbosity`: 로그 상세도
  - `0`: 끔
  - `1`: Action, Reward
  - `2`: Actors + 1
  - `3`: Observation Tensor + 2
- `--test`: 테스트 모드 활성화
- `--test_model`: 특정 모델 파일 지정 (예: `best_120238`)
- `--test_last`: 최신 모델 사용 (best 대신)

### CARLA 서버 옵션

- `-carla-server`: 서버 모드로 실행
- `-fps=20`: 초당 프레임 수
- `-world-port=2000`: 포트 번호
- `-windowed`: 창 모드
- `-ResX=1280 -ResY=720`: 해상도
- `-carla-no-hud`: HUD 비활성화
- `-quality-level=Low`: 그래픽 품질 (성능 향상)
- `DISPLAY=`: 앞에 추가하면 화면 없이 실행 (더 빠름)

## 알고리즘 선택

[config.yaml](tools/cfgs/config.yaml)에서 `POLICY.NAME`을 변경:

- `DDPG`: Deep Deterministic Policy Gradient
- `TRPO`: Trust Region Policy Optimization (mpi4py 필요)
- `PPO2`: Proximal Policy Optimization
- `A2C`: Advantage Actor-Critic

사전 학습된 모델:
- Agent ID 1: DDPG
- Agent ID 2: TRPO
- Agent ID 3: A2C
- Agent ID 4: PPO2

## 결과 시각화

```bash
python3 monitor_plot.py --agent_ids 1 2 --window_size 100 --colors red blue --lr DDPG TRPO --alpha 0.1 --n_steps 1e5
```

## 문제 해결

### 1. CARLA 서버 연결 실패
```
RuntimeError: time-out of 2000ms while waiting for the simulator
```
**해결:** CARLA 서버가 실행 중인지 확인, 포트가 2000인지 확인

### 2. TensorFlow 설치 오류
```
Could not find a version that satisfies the requirement tensorflow==1.14
```
**해결:** Python 3.7 환경인지 확인 (`python --version`)

### 3. mpi4py 설치 실패
```
error: Cannot compile MPI programs
```
**해결:** MPI 설치
```bash
sudo apt-get install libopenmpi-dev openmpi-bin
pip install mpi4py
```

### 4. CARLA egg 파일 import 오류
```
ModuleNotFoundError: No module named 'carla'
```
**해결:** CARLA API 재설치
```bash
easy_install --user --no-deps /home/hyunchul/carla_simulator/PythonAPI/carla/dist/carla-0.9.14-py3.7-linux-x86_64.egg
```

### 5. Gym 환경 등록 오류
```
gym.error.UnregisteredEnv: No registered env with id: CarlaGymEnv-v1
```
**해결:** carla_gym 패키지가 Python 경로에 있는지 확인
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## 프로젝트 구조

```
RL-frenet-trajectory-planning-in-CARLA-master/
├── agents/
│   └── reinforcement_learning/    # Stable Baselines (RL 알고리즘)
├── carla_gym/
│   └── envs/                      # OpenAI Gym 환경 정의
├── tools/
│   └── cfgs/
│       └── config.yaml            # 주요 설정 파일
├── logs/                          # 학습 로그 및 모델 저장
├── run.py                         # 메인 실행 스크립트
├── config.py                      # 설정 로더
├── monitor_plot.py                # 결과 시각화
└── setup_env.sh                   # 환경 설정 스크립트
```

## CARLA 0.9.9 → 0.9.14 변경사항

이 프로젝트는 원래 CARLA 0.9.9용이지만, 0.9.14와 대부분 호환됩니다:

✅ **호환되는 기능:**
- Python API 기본 구조
- 센서 및 액터 제어
- Gym 환경 인터페이스

⚠️ **주의사항:**
- Traffic Manager 동작이 약간 다를 수 있음
- 일부 맵 레이아웃 변경 가능
- 물리 엔진 개선으로 차량 동작이 미세하게 달라질 수 있음

## 추가 자료

- [CARLA 공식 문서](https://carla.readthedocs.io/)
- [Stable Baselines 문서](https://stable-baselines.readthedocs.io/)
- [원본 논문](https://arxiv.org/abs/2011.13098)

## 라이선스

이 프로젝트는 원본 저장소의 라이선스를 따릅니다.
원본: https://github.com/MajidMoghadam2006/RL-frenet-trajectory-planning-in-CARLA
