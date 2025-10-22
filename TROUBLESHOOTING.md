# Troubleshooting Guide

## Traffic Manager Port Binding Error

### Error Message:
```
RuntimeError: trying to create rpc server for traffic manager; but the system failed to create because of bind error.
```

### Cause:
Traffic Manager 포트(기본 8000)가 이미 사용 중입니다. 이는 다음과 같은 경우에 발생합니다:
1. 이전 CARLA 실행이 제대로 종료되지 않음
2. 다른 CARLA 인스턴스가 실행 중
3. 다른 프로세스가 해당 포트를 사용 중

### Solution 1: 프로세스 종료 (권장)

```bash
# 1. 모든 CARLA 프로세스 종료
pkill -9 -f CarlaUE4
pkill -9 -f python.*run.py

# 2. 포트 사용 확인
sudo lsof -i :8000
# 또는
sudo netstat -tulpn | grep 8000

# 3. 특정 프로세스 종료 (필요 시)
sudo kill -9 <PID>

# 4. CARLA 서버 재시작
cd /path/to/CARLA_0.9.X
./CarlaUE4.sh

# 5. 스크립트 재실행
python3 run.py --cfg_file=tools/cfgs/config.yaml --agent_id=1 \
  --env=CarlaGymEnv-v1 --play_mode=1 --test --test_model=best_122020
```

### Solution 2: 다른 포트 사용

```bash
# Traffic Manager 포트를 다른 번호로 변경
python3 run.py --cfg_file=tools/cfgs/config.yaml --agent_id=1 \
  --env=CarlaGymEnv-v1 --play_mode=1 --test --test_model=best_122020 \
  --tm_port=8100
```

### Solution 3: 코드 수정 완료 (자동 처리)

이제 코드가 이 에러를 자동으로 처리합니다:
- EV(hero)와 SV들은 autopilot을 사용하지 않으므로 에러를 무시합니다
- 실제로 Traffic Manager를 사용하지 않기 때문에 포트 바인딩 실패는 문제가 되지 않습니다

**참고**: EV는 RL로, SV들은 CruiseControl(PID + IDM)로 제어되므로 Traffic Manager autopilot이 필요 없습니다.

---

## Common Errors and Solutions

### 1. Model Not Found

**Error:**
```
[WARNING] RL model not found at logs/agent_1/models/best_122020.zip
```

**Solution:**
```bash
# 모델 파일 경로 확인
ls logs/agent_1/models/

# 다른 모델 사용
python3 run.py --test --test_model=<available_model_name>

# 또는 config.yaml에서 경로 수정
# RL_MODEL_PATH: logs/agent_1/models/<your_model_name>.zip
```

### 2. CARLA Connection Failed

**Error:**
```
RuntimeError: time-out of 2000ms while waiting for the simulator, make sure the simulator is ready and connected to <host>:<port>
```

**Solution:**
```bash
# 1. CARLA 서버가 실행 중인지 확인
ps aux | grep CarlaUE4

# 2. CARLA 서버 시작 (별도 터미널)
cd /path/to/CARLA_0.9.X
./CarlaUE4.sh -quality-level=Low

# 3. 호스트/포트 확인
python3 run.py --carla_host=127.0.0.1 --carla_port=2000 ...

# 4. 타임아웃 증가 (필요시 코드 수정)
# carla_env_v1.py의 client.set_timeout() 값 증가
```

### 3. SV Speed Too Slow/Fast

**Problem:** SV들이 EV보다 너무 느리거나 빠름

**Solution:**
[tools/cfgs/config.yaml](tools/cfgs/config.yaml) 수정:
```yaml
TRAFFIC_MANAGER:
  MIN_SPEED: 12.50  # 조정 (m/s)
  MAX_SPEED: 14.72  # 조정 (m/s)
```

**참고:**
- EV 목표 속도: 13.89 m/s (50 km/h)
- SV 속도는 EV와 비슷하게 설정하는 것이 좋음

### 4. RL-SV Switch Fails

**Error:**
```
[ERROR] Failed to switch SV to RL control: ...
```

**Common Causes & Solutions:**

#### A. Motion Planner Initialization Error
```python
AttributeError: 'NoneType' object has no attribute 's'
```
**Fixed:** 코드가 CruiseControl에서 Frenet 상태를 직접 가져오도록 수정됨

#### B. Model Not Loaded
```
[WARNING] RL model not loaded, cannot switch SV to RL control
```
**Solution:** 모델 경로 확인 및 사전 로딩 확인

### 5. Pygame Visualization Issues

**Problem:** 2D 화면이 나타나지 않거나 검은 화면

**Solution:**
```bash
# 1. Pygame 설치 확인
pip install pygame

# 2. Display 환경 변수 설정 (Linux)
export DISPLAY=:0

# 3. play_mode 확인
python3 run.py --play_mode=1  # 2D
python3 run.py --play_mode=2  # 3D CARLA
python3 run.py --play_mode=0  # No visualization
```

### 6. Vehicle Colors Not Showing

**Problem:** 2D에서 차량이 모두 같은 색으로 보임

**Solution:**
- 2D pygame: 코드에서 자동으로 색상 처리 (Blue/Gray/Orange)
- 3D CARLA: 차량 blueprint 색상은 스폰 시 설정됨
- HUD legend 확인: F1 키로 HUD 토글

**확인 사항:**
```python
# ModuleWorld._render_vehicles()가 올바르게 색상 설정하는지 확인
# Blue (0,0,255): EV
# Gray (128,128,128): SV (Cruise)
# Orange (255,165,0): SV (RL)
```

### 7. No Vehicles Spawned

**Problem:** EV만 스폰되고 SV가 없음

**Solution:**
```yaml
# config.yaml 확인
TRAFFIC_MANAGER:
  N_SPAWN_CARS: 6  # 0이 아닌지 확인
  SPAWN_RANGE_S: 10  # 충분한 범위인지 확인
```

**Debug:**
```python
# 콘솔에서 확인
# "TrafficManager: Spawned X SVs around EV at s=..." 메시지 확인
# X가 6이어야 함
```

### 8. Simulation Runs Too Slow

**Problem:** FPS가 낮고 느림

**Solution:**
```bash
# 1. CARLA 품질 낮춤
./CarlaUE4.sh -quality-level=Low

# 2. 2D 시각화 사용 (더 빠름)
python3 run.py --play_mode=1

# 3. 시각화 끄기 (최고 속도)
python3 run.py --play_mode=0

# 4. GPU 사용 확인
nvidia-smi
```

### 9. Episode Ends Immediately

**Problem:** 에피소드가 바로 종료됨

**Possible Causes:**
1. **Collision:** 스폰 시 차량 충돌
2. **Off-road:** 차량이 도로 밖으로 나감
3. **Track finished:** 목표 거리 도달

**Debug:**
```python
# 콘솔 출력 확인
# "Collision happened!" 또는 "Finished the race" 메시지 확인

# 충돌 방지를 위해 SPAWN_RANGE_S 증가
SPAWN_RANGE_S: 15  # 더 넓은 범위
```

---

## Performance Optimization

### Recommended Settings for Smooth Simulation:

```yaml
# config.yaml
CARLA:
  DT: 0.1  # 시뮬레이션 타임스텝

TRAFFIC_MANAGER:
  N_SPAWN_CARS: 6  # 차량 수 (많을수록 느림)

GYM_ENV:
  LOOK_BACK: 30  # 관측 히스토리 길이
  TIME_STEP: 4   # 시간 샘플링
```

### CARLA Server Settings:

```bash
# Low quality, faster
./CarlaUE4.sh -quality-level=Low -prefernvidia

# Medium quality
./CarlaUE4.sh -quality-level=Epic

# With specific GPU
./CarlaUE4.sh -quality-level=Low -prefernvidia -graphicsadapter=0
```

---

## Debugging Tips

### Enable Verbose Output:

```bash
python3 run.py --verbosity=2 ...
```

### Check Logs:

```bash
# 실행 중 로그 확인
tail -f logs/agent_1/monitor.csv

# 에러 로그 확인
grep ERROR <output_log>
grep WARNING <output_log>
```

### Test Without RL-SV:

모든 기능을 테스트하기 전에 기본 기능부터 확인:

```bash
# 1. EV만 테스트 (SV 없이)
# config.yaml에서 N_SPAWN_CARS: 0

# 2. 시각화 없이 테스트
python3 run.py --play_mode=0 ...

# 3. 짧은 에피소드 테스트
# config.yaml에서 TRACK_LENGTH: 100
```

---

## Getting Help

### Information to Provide:

버그 리포트 시 다음 정보를 포함하세요:

1. **Full error traceback**
2. **Command used:**
   ```bash
   python3 run.py --cfg_file=... --agent_id=... ...
   ```
3. **CARLA version:**
   ```bash
   cat /path/to/CARLA/VERSION
   ```
4. **Python version:**
   ```bash
   python3 --version
   ```
5. **Environment info:**
   ```bash
   pip list | grep -E "carla|gym|stable-baselines|pygame|numpy"
   ```
6. **System info:**
   ```bash
   uname -a
   nvidia-smi  # GPU 정보
   ```

### Quick Health Check:

```bash
# 모든 설정 확인
echo "=== CARLA Server ==="
ps aux | grep CarlaUE4

echo "=== Python Packages ==="
pip list | grep -E "carla|gym|stable|pygame"

echo "=== Model Files ==="
ls -lh logs/agent_1/models/

echo "=== Config ==="
cat tools/cfgs/config.yaml | grep -A 5 "TRAFFIC_MANAGER"

echo "=== Ports ==="
sudo lsof -i :2000  # CARLA
sudo lsof -i :8000  # Traffic Manager
```

---

## Known Limitations

1. **Single RL-SV:** 현재 한 번에 하나의 SV만 RL로 전환 가능
2. **Model Compatibility:** RL-SV와 EV는 동일한 observation space 필요
3. **Port Conflicts:** Traffic Manager 포트가 이미 사용 중이면 에러 발생 (이제 자동 처리됨)
4. **Memory:** 많은 차량으로 오래 실행 시 메모리 사용량 증가

---

## Quick Reference

### Essential Commands:

```bash
# 1. Kill all CARLA processes
pkill -9 -f CarlaUE4 && pkill -9 -f python.*run.py

# 2. Start CARLA server
cd /path/to/CARLA && ./CarlaUE4.sh -quality-level=Low

# 3. Run simulation (2D visualization)
python3 run.py --cfg_file=tools/cfgs/config.yaml \
  --agent_id=1 --env=CarlaGymEnv-v1 \
  --play_mode=1 --test --test_model=best_122020

# 4. Run with different port
python3 run.py ... --tm_port=8100

# 5. Check ports
sudo lsof -i :2000 :8000
```

### Key Configuration Parameters:

| Parameter | Location | Purpose | Default |
|-----------|----------|---------|---------|
| `N_SPAWN_CARS` | config.yaml | Number of SVs | 6 |
| `EV_LANE_INDEX` | config.yaml | EV spawn lane | 0 |
| `RL_SWITCH_TIME` | config.yaml | Time to switch SV to RL | 5.0 s |
| `MIN_SPEED/MAX_SPEED` | config.yaml | SV speed range | 12.5-14.72 m/s |
| `--play_mode` | Command line | Visualization | 0/1/2 |
| `--tm_port` | Command line | Traffic Manager port | 8000 |

---

**Last Updated:** 2025-10-22
**Version:** 2.0 (Post Traffic Manager Fix)
