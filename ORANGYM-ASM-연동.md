# ORANGYM on/off, duty, ASM 연동

기준 시각: 2026-12-04

Gym `asm_state`는 mmWave 셀의 모드를 CSV로 넣고, ns-3 `scenario-asm-verify`가 그 파일을 읽어 적용한다. RIC의 E2SM-CCC JSON 경로와 다르다. 한 실행은 `on_off`, `duty_mode`, `asm` 중 하나만 쓴다.

## 맞출 브랜치

| 역할 | 저장소 | 브랜치 | 커밋 |
| --- | --- | --- | --- |
| Gym | https://github.com/jaewook2/nsorangym_gym/tree/asm_state | `asm_state` | [`dfa3cea`](https://github.com/jaewook2/nsorangym_gym/commit/dfa3cea) |
| ns-3 mmWave | https://github.com/jaewook2/nsorangym_mmwave/tree/asm_state | `asm_state` | [`68b2c84`](https://github.com/jaewook2/nsorangym_mmwave/commit/68b2c84) |
| oran-interface | https://github.com/jaewook2/nsorangym_nsoran/tree/main | `main` | [`584e959`](https://github.com/jaewook2/nsorangym_nsoran/commit/584e959) |
| E2SIM | https://github.com/jaewook2/nsorangym_e2sim | `main` | Gym `asm_state` README가 지정 |

mmWave `asm_state`는 duty 브랜치 [`asm_duty` `83097e1`](https://github.com/jaewook2/nsorangym_mmwave/commit/83097e1) 위에 상태기계 커밋이 하나 더 있는 브랜치다. 그래서 같은 바이너리가 duty cycle과 ASM duration을 모두 가지고, `AsmStateMachine` 값으로 고른다.

`asm_state`의 `contrib`는 비어 있다. nsoran `main`을 `nsorangym_mmwave/contrib/oran-interface`에 따로 클론한다.

이 PC에서 지금 열려 있는 mmWave는 `CCC`, Gym 로컬 브랜치 이름은 `RIC_V2`다. `RIC_V2`는 GitHub `asm_state`보다 3커밋 뒤이고 원격 브랜치가 없다. 이 루프를 돌릴 때는 위 표의 `asm_state`를 쓴다.

mmWave `CCC`는 `asm_state` 이후 커밋이라 CSV 제어 코드도 들어 있다. `CCC`가 추가한 것은 RIC JSON이다. Gym은 그 JSON을 보내지 않는다.

## 제어가 지나가는 길

1. `AsmEnv`가 행동을 모드 번호 1–6으로 바꾼다.
2. `ActionController`가 시뮬레이션 디렉터리의 `asm_actions_for_ns3.csv`에 `timestamp,cellId,asmMode`를 쓴다. 같은 내용이 `AsmActions.txt`에 남는다.
3. `scenario-asm-verify`가 세마포어로 Gym과 맞춘 뒤 그 CSV를 읽는다.
4. 각 mmWave gNB의 `SetAsmMode`가 적용한다.

셀 id는 LTE가 1번이고 mmWave는 2번부터다. gNB가 2개면 셀 2와 셀 3이다.

## 세 가지 모드

| Gym `kind` | 행동 | ns-3 | 제약 |
| --- | --- | --- | --- |
| `on_off` | 0은 모드 1, 1은 모드 6 | `AsmStateMachine=false`. 모드 6은 바로 TurnOff | 모든 셀을 동시에 끄지 않음 |
| `duty_mode` | 0–5가 모드 1–6 | `AsmStateMachine=false`. duty cycle만 즉시 변경 | 한 스텝에 ±1. 모든 셀을 동시에 끄지 않음 |
| `asm` | 0–5가 모드 1–6 | `AsmStateMachine=true`. 부품 duration 전이 | 모든 셀 OFF 허용. 전이 중 새 목표는 ns-3가 무시 |

`duty`와 `asm_ppo`라는 이름은 `duty_mode`로 들어간다. `onoff`는 `on_off`로 들어간다.

`kind`가 `asm`일 때만 Gym이 시나리오 인자 `asmStateMachine=1`을 넣는다. `on_off`와 `duty_mode`는 시나리오 기본값 `false`를 쓴다.

duty cycle은 `AsmDutyCycle`이다. 모드 6은 0이고, 그 외는 `(5 - mode) * 0.25`라서 1은 100%, 2는 75%, 3은 50%, 4는 25%, 5는 0%다. 모드 5는 데이터 심볼이 0이어도 셀은 켜져 있고, 모드 6은 TurnOff다.

ASM duration은 모드가 지나가는 단계의 시간을 더한다. PA 35.5 µs, RF 0.5 ms, 베이스밴드 5 ms, Control과 Minimal 사이 0.5 s, Minimal과 OFF 사이 0.5 s다.

## Gym 코드

저장소: https://github.com/jaewook2/nsorangym_gym/tree/asm_state

| 파일 | 역할 |
| --- | --- |
| `src/environments/asm_env.py` | `on_off`, `duty_mode`, `asm` 행동 변환, 관측, 보상. `asm`일 때 `asmStateMachine`을 켠다 |
| `src/nsoran/action_controller.py` | CSV에 제어를 기록 |
| `src/nsoran/ns_env.py` | ns-3 프로세스를 띄우고 세마포어로 한 스텝을 맞춘다 |
| `examples/duty.py` | `--kind on_off` 또는 기본값 `duty_mode`로 무작위 스텝 |
| `examples/duty_ppo.py` | `duty_mode` PPO |
| `examples/asm.py` | `kind=asm` 무작위 스텝 |
| `examples/asm_ppo.py` | `--kind on_off`, `duty_mode`, `asm`. `both`는 on/off와 duty를 이어서 학습 |
| `toy_example.md` | 한 번 실행한 출력과 파일을 읽는 방법 |

시나리오 설정 예는 `src/environments/scenario_configurations/asm_use_case.json`이다.

## ns-3 mmWave 코드

저장소: https://github.com/jaewook2/nsorangym_mmwave/tree/asm_state

| 파일 | 역할 |
| --- | --- |
| `scratch/scenario-asm-verify.cc` | Gym CSV를 읽고 `AsmStateMachine`, `ControlFileNameAsm`을 gNB에 넣는다. 빌드 대상 이름도 `scenario-asm-verify` |
| `src/mmwave/model/mmwave-enb-net-device.cc` | `SetAsmMode`. 상태기계가 켜져 있으면 `AsmCommandTarget`, 꺼져 있으면 duty를 바로 적용하고 모드 6에서 `ApplyAsmTurnOff` |
| `src/mmwave/model/mmwave-enb-net-device.h` | ASM 상태, duration, 제어 파일 이름 |
| `src/mmwave/model/mmwave-mac-scheduler.cc` | `AsmDutyCycle`, `GetAvailableDataSymbols`. 상태기계의 데이터 게이트가 켜지면 심볼은 허용 또는 0 |

모드 6의 핸드오버는 gNB가 LTE RRC를 호출하고, RRC가 X2로 사용자를 옮긴다.

## 실행

```bash
git clone -b asm_state https://github.com/jaewook2/nsorangym_mmwave.git
git clone -b main https://github.com/jaewook2/nsorangym_nsoran.git \
  nsorangym_mmwave/contrib/oran-interface
cd nsorangym_mmwave
./ns3 configure --enable-examples --disable-gtk --disable-werror
./ns3 build scenario-asm-verify
```

```bash
git clone -b asm_state https://github.com/jaewook2/nsorangym_gym.git
cd nsorangym_gym
python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install -e .
pip install "stable-baselines3>=2.3" torch
export NS3_PATH=/path/to/nsorangym_mmwave
export NS3_SKIP_BUILD=1
```

```bash
python examples/duty.py --kind on_off --num_steps 4
python examples/duty.py --kind duty_mode --num_steps 4
python examples/asm.py
```

정상 실행은 `Launch reset done` 뒤에 스텝마다 `reward=`가 나온다. 적용 모드는 결과 디렉터리의 `AsmActions.txt`와 ns-3 `stderr`의 ASM 로그로 본다.
