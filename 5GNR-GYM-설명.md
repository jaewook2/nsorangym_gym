# 5gnr_gym 설명

기준 시각: 2026-12-04

이 브랜치는 5G-LENA와 Gym을 파일과 세마포어로 연결한 단계다. mmWave ASM의 `on_off`, `duty_mode`, `asm` 학습은 `asm_state`에 있고, 이 브랜치에는 없다.

브랜치: https://github.com/jaewook2/nsorangym_gym/tree/5gnr_gym

팁 커밋: [`569e6f4`](https://github.com/jaewook2/nsorangym_gym/commit/569e6f4) `Harden LENA TS gym handshake and document logging vs gym modes.` (2026-09-09)

공통 조상은 `c739f1d` `Updata ts action`이다. 거기서 `5gnr_gym`은 LENA Traffic Steering 연결로 갔고, `asm_state`는 mmWave `scenario-asm-verify`의 에너지 모드로 갔다.

## 붙는 ns-3

README가 가리키는 시뮬레이터는 `NSORAN_5GLENA`가 들어간 `ns-3-dev`다. 이 테스트 폴더의 `nsorangym_mmwave`가 아니다. 시나리오 이름은 `lena-oran-test`다.

| 모드 | 플래그 | 동작 |
| --- | --- | --- |
| 로깅만 | `useSemaphores=0`, `controlFileName` 비움 | ns-3가 `uemeas`, `cellmeas`와 trace를 쓴다. Gym 없이 실행한다 |
| Gym | `useSemaphores=1`, `controlFileName=ts_actions_for_ns3.csv` | POSIX 세마포어와 제어 CSV. Python이 세마포어를 올려야 ns-3가 `sem_wait`에서 진행한다 |

로깅만 실행하는 예:

```bash
cd ~/ns-3-dev
./ns3 run "lena-oran-test --simTime=2 --useSemaphores=0"
```

## Gym이 하는 일

제어 형식은 기존 wineslab Traffic Steering과 같다. 한 줄은 `timestamp,ueId,nrCellId`다.

| 파일 | 역할 |
| --- | --- |
| `src/environments/lena_ts_env.py` | `LenaTrafficSteeringEnv`. 시나리오 기본값은 `lena-oran-test` |
| `examples/lena_traffic_steering.py` | 핸드셰이크 시험. 행동을 전부 0으로 넣어 3스텝을 진행한다 |
| `src/environments/scenario_configurations/lena_ts_use_case.json` | UE 3, gNB 1, `simTime` 3초, 주기 0.1초, 세마포어와 CSV를 켠다 |
| `src/nsoran/ns_env.py` | `skip_configuration`이면 ns-3를 다시 빌드하지 않는다. 예제는 이 값이 기본이다 |

행동은 UE마다 정수 하나다. 0이면 그 UE를 건너뛰고, 1 이상이면 그 번호를 대상 셀로 CSV에 쓴다. 관측으로 읽으려는 열은 `RRU.PrbUsedDl`, `DRB.MeanActiveUeDl`, `TB.TotNbrDlInitial`이다. 읽기에 실패하면 0으로 채운다. `_compute_reward`는 항상 0을 반환한다.

`lena_ts_env.py` 주석대로, LENA 안에서 이 명령으로 핸드오버를 실행하는 부분은 아직 파싱과 로그만 한다. 예제의 `TEST PASS`는 세마포어와 파일이 왕복했다는 뜻이다.

## 이 폴더

이 설명은 `5gnr_gym`만 받은 체크아웃 `/home/pknu-boo/nsorangym_mmwave_test_0914/nsorangym_gym_5gnr`에서 작성했다. 같은 저장소의 다른 작업 트리는 `RIC_V2`에 남아 있다.
