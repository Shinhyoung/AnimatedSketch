# RealSense × AnimatedDrawings (Docker-Free)

Intel RealSense D455 카메라로 손그림을 실시간 촬영하여 [Meta AnimatedDrawings](https://github.com/facebookresearch/AnimatedDrawings) 파이프라인으로 자동 애니메이션화하는 PC 데스크톱 애플리케이션입니다. **Docker 없이** 순수 Python 환경에서 로컬 TorchServe를 구동하여 ML 추론을 수행합니다.

## 주요 특징

- 🎥 **RealSense D455 실시간 프리뷰** — 전용 캡처 스레드로 프레임 스틸링·메인 스레드 블로킹 제거
- ✂️ **자동 전처리** — 흰 배경 기반 원근 보정 및 정사각 크롭(OpenCV)
- 🤖 **로컬 ML 추론** — 캐릭터 검출(MaskR-CNN) + 포즈 추정(HRNet 계열) on TorchServe
- 🦴 **자동 리깅 + BVH 리타겟** — 6종 모션(dab, jumping, wave_hello, zombie, jumping_jacks, jesse_dance)을 그림에 맞춰 변형
- 📹 **비디오 → 커스텀 모션** — 임의의 .mp4 영상을 MediaPipe BlazePose 3D로 분석해 Mixamo BVH로 변환 후 캐릭터에 적용 (Apache 2.0 라이선스)
- 🔧 **주석 수동 보정** — AnimatedDrawings 공식 `fix_annotations` Flask 앱을 GUI/Gradio에서 한 번 클릭으로 띄우고, 보정 후 같은 세션을 다시 렌더
- 🎬 **2D 스킨드 메쉬 렌더** — OpenGL 기반 GIF/MP4 출력
- 🖥️ **tkinter GUI** — 라이브 프리뷰, 모션 선택, TorchServe 상태 표시, 결과 재생
- 🪞 **실시간 미러링** — RealSense/웹캠 + MediaPipe로 33 keypoint를 뽑아 OSC로 렌더 프로세스에 전달, 캐릭터가 사용자를 실시간으로 따라함 (1인 트래킹)
- 🎭 **다인 세션 (FaceID 매칭)** — 4~5명이 각자 얼굴 사진 + 손그림을 등록하면 YOLO 다인 트래킹 + SCRFD/AdaFace 얼굴 인식으로 각자의 캐릭터가 자기만 따라 함
- 🦾 **정확한 pose · 깊이 인식 파이프라인** — YOLO detect+track 위에 **RTMPose ONNX**(rtmpose-x 384×288, AP 79%)로 keypoint를 얻고, **RealSense depth**를 각 keypoint에 aligned-sample해 팔·손 z-order를 정확히 잡음. One Euro 필터로 흔들림 감쇠.

## 동작 흐름

```
┌─ D455 컬러 프레임 ───▶ 전처리(원근 보정·정사각 크롭)
│
│                        ┌─ drawn_humanoid_detector (.mar)
├─ localhost:8080 ◀──────┤
│                        └─ drawn_humanoid_pose_estimator (.mar)
│
├─ mask.png / texture.png / char_cfg.yaml 생성
│
├─ BVH 모션 로드 + PCA 기반 리타겟
│
└─ 자식 프로세스(GLFW/OpenGL)에서 렌더 ─▶ animation.gif
```

## 사전 요구사항

| 항목 | 버전 | 설치 링크 |
|---|---|---|
| Python | 3.8.13 (conda 환경 권장) | [Miniconda](https://docs.conda.io/en/latest/miniconda.html) |
| Java JDK | 17 이상 (TorchServe 실행) | [Adoptium Temurin](https://adoptium.net/temurin/releases/) |
| Intel RealSense SDK | 2.55+ | [librealsense releases](https://github.com/IntelRealSense/librealsense/releases) |
| Git | 최신 | [git-scm](https://git-scm.com/) |
| GPU | 선택 사항 | CPU 빌드로도 동작 |

> **Note**: Java 설치 후 `JAVA_HOME` 환경변수 설정 및 PATH 등록 필수.

## 설치

```bash
# 저장소 클론
git clone https://github.com/Shinhyoung/AnimatedSketch.git
cd AnimatedSketch

# 자동 설치 (AnimatedDrawings clone + conda 환경 + 의존성 + .mar 모델 다운로드)
setup_env.bat          # Windows
./setup_env.sh         # Linux/Mac
```

설치 스크립트가 수행하는 작업:
1. Meta `AnimatedDrawings` 저장소를 `AnimatedDrawings/`로 클론
2. Conda 환경 `animated_drawings` 생성 (Python 3.8.13)
3. `pip install -e AnimatedDrawings/` + `requirements.txt` 설치 (PyTorch, mmdet/mmpose/mmcv-full, pyrealsense2 등)
4. GitHub Releases에서 `drawn_humanoid_detector.mar` (312 MB) + `drawn_humanoid_pose_estimator.mar` (358 MB) 다운로드

## 실행

```bash
# TorchServe 기동 (최초 1회 또는 재부팅 후)
start_torchserve.bat   # Windows
./start_torchserve.sh  # Linux/Mac

# 헬스체크
curl http://localhost:8080/ping
# → { "status": "Healthy" }

# 환경 활성화 후 앱 실행
conda activate animated_drawings
python main.py                                   # GUI 모드 (D455 필수)
python main.py --dummy-capture                   # 카메라 없이 GUI UI 확인
python main.py --auto-serve                      # TorchServe 자동 기동/정지
python main.py --image path/to/drawing.png \
               --output ./output/my_run \
               --motion wave_hello --headless    # 헤드리스 단일 실행
```

종료:

```bash
stop_torchserve.bat    # Windows
./stop_torchserve.sh   # Linux/Mac
```

## 웹 데모 (Gradio)

TorchServe가 기동된 상태에서 브라우저에서 파이프라인을 실행할 수 있습니다.

```bash
conda activate animated_drawings
python demo/app.py                      # 기본: 0.0.0.0:7860 + gradio.live 공유 시도
python demo/app.py --no-share           # 로컬/LAN 전용
python demo/app.py --port 8000          # 포트 변경
```

- **LAN 공유**: 같은 네트워크의 다른 기기에서 `http://<호스트-IP>:7860` 접속
- **퍼블릭 URL**: `gradio.live` 터널 실패 시 [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-apps/install-and-setup/tunnel-guide/) 사용

```bash
# cloudflared 다운로드 (Windows 예시, 1회)
curl -L -o tools/cloudflared.exe https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe

# Gradio가 실행 중인 상태에서 별도 터미널
tools/cloudflared.exe tunnel --url http://localhost:7860
# → https://<무작위-이름>.trycloudflare.com URL 출력
```

데모 화면에서 이미지 업로드 또는 웹캠 촬영 → 모션 선택 → **애니메이션 생성** 버튼. 처리에 15~20초 소요되며 GIF가 우측에 재생됩니다.

## 사용 가능한 모션

| 이름 | 설명 | BVH 스켈레톤 | 적용 리타겟 |
|---|---|---|---|
| `dab` | 팔을 얼굴로 접는 댑 춤 (기본값) | fair1 | `fair1_ppf` |
| `jumping` | 제자리 점프 | fair1 | `fair1_ppf` |
| `wave_hello` | 손 흔들며 인사 | fair1 | `fair1_ppf` |
| `zombie` | 좀비 걸음 | fair1 | `fair1_ppf` |
| `jumping_jacks` | 팔벌려뛰기 | cmu1 | `cmu1_pfp` |
| `jesse_dance` | 자유 댄스 (가장 긴 1,007 프레임) | rokoko | `mixamo_fff` |

모션 선택 시 호환 리타겟은 [pipeline/animation_runner.py](pipeline/animation_runner.py)의 `MOTION_RETARGET_MAP`에서 자동 결정됩니다. GUI/웹 데모 드롭다운은 `AnimatedDrawings/examples/config/motion/*.yaml`을 스캔해 자동 갱신되므로, BVH 파일과 motion config YAML을 추가하면 별도 코드 변경 없이 새 모션이 노출됩니다.

## 비디오에서 커스텀 모션 추출 (.mp4 → BVH)

GUI/웹 데모/CLI에서 **모션 소스를 "비디오"로 선택**하면 임의의 영상을 분석해 손그림 캐릭터에 적용합니다.

```
.mp4 → MediaPipe BlazePose 3D (33개 3D 키포인트)
     → IK + Mixamo 본 이름 BVH 작성 (pipeline/bvh_writer.py)
     → 임시 motion config YAML 생성
     → 기존 mixamo_fff retarget 으로 캐릭터에 적용
```

**CLI 사용 예**:
```bash
python main.py --image draw.png --custom-video dance.mp4 \
               --output ./output/custom_run --headless
```

**구성 요소 / 라이선스**:
| 도구 | 라이선스 | 용도 |
|---|---|---|
| MediaPipe Pose (BlazePose GHUM 3D) | Apache 2.0 | 비디오 → 3D 키포인트 |
| 자체 IK + BVH 작성 ([pipeline/bvh_writer.py](pipeline/bvh_writer.py)) | MIT (본 저장소) | 3D 키포인트 → Mixamo BVH |

**입력 가이드**:
- 인물 한 명이 명확히 보이는 영상 (전신 또는 상반신)
- 카메라가 고정된 영상이 가장 안정적 (흔들리는 영상은 결과가 불안정할 수 있음)
- 영상 길이/해상도에 제한은 없으나, 처리 시간은 영상 길이의 0.5~2배 (해상도·CPU에 따라 다름)
- 첫 실행 시 MediaPipe가 작은 모델 가중치(약 9MB)를 자동 다운로드합니다

**처리 흐름**:
1. 자식 프로세스에서 OpenCV로 프레임 디코딩 → MediaPipe Pose `model_complexity=2`로 3D world landmarks 추출 (단위: 미터)
2. 미터 → 센티미터 + Y/Z 부호 반전 좌표 변환 (BVH: +Y up, +X 캐릭터-왼쪽, +Z 앞=화면 쪽)
3. 트렁크는 어깨선·힙선·척추선으로 frame 구성, 사지는 per-joint swing 회전(rest 방향 → 실제 방향)
4. `Yrotation Xrotation Zrotation` 채널 + intrinsic YXZ Euler로 BVH 작성 (rokoko/jesse_dance와 동일 컨벤션)
5. `mixamo_fff` retarget이 본 이름 매칭으로 캐릭터에 적용

> **Z 부호 반전 이유**: MediaPipe는 "smaller z = 카메라에 가까움"인데 AnimatedDrawings는 forward 축을 +X로 정렬한 뒤 X좌표가 큰 본을 앞에 렌더한다 ([animated_drawing.py:402-407](AnimatedDrawings/animated_drawings/model/animated_drawing.py#L402-L407)). 우리 BVH의 +Z가 회전 후 +X가 되므로 두 컨벤션을 맞추려면 부호 반전이 필요. 이 처리 덕분에 손이 얼굴 앞에 있을 때 정확히 가림 효과가 적용된다.

## 실시간 미러링 (카메라 → 캐릭터)

카메라 앞에서 움직이면 손그림 캐릭터가 실시간으로 따라 합니다. 두 개의 자식 프로세스가 OSC(UDP)로 통신합니다.

```
┌─ 카메라 프로세스 (pipeline/live_pose_sender.py) ─────────────┐
│  RealSense/웹캠 → MediaPipe BlazePose (33 landmarks)         │
│  → OSC /pose/frame  (localhost:9000)                         │
└────────────────────────┬─────────────────────────────────────┘
                         │ UDP
┌────────────────────────▼─────────────────────────────────────┐
│  렌더 프로세스 (scripts/live_mirror_cli.py, GLFW 메인 스레드) │
│  LivePoseReceiver ← OSC                                       │
│  → Retargeter.update_from_live_landmarks(landmarks)          │
│  → 캐릭터 rig 갱신 → GLFW 렌더 (30~60 fps)                    │
└──────────────────────────────────────────────────────────────┘
```

### Gradio에서 시작

**🎥 실시간 미러링** Accordion을 열고 캐릭터 소스를 지정 후 **▶ 시작**:

- **① 이미지 업로드 (원-스텝)** — 아코디언 상단 `이미지 업로드` 위젯에 손그림 넣기. 시작 버튼을 누르면 새 세션이 자동으로 만들어져 전처리·주석 생성(~10~15초)까지 알아서 처리한 뒤 곧바로 미러링이 시작됩니다. 별도의 "애니메이션 생성" 단계 필요 없음.
- **② char 폴더 경로** — 이미 만든 char 폴더가 있으면 경로를 넣어 재사용
- **③ 자동** — 위 둘 다 비워두면 가장 최근에 만든 세션의 char 폴더를 사용

시작 후 별도 GLFW 창이 열립니다 (Gradio 안 재생 아님). 카메라 앞에서 움직이면 캐릭터가 따라 합니다. 종료: GLFW 창에서 `Q`/`ESC` 또는 UI의 **⏹ 정지**.

**디버그 옵션 (두 창을 나란히 비교)**:
- **🐛 카메라 미리보기 창 표시** — OpenCV 창에 MediaPipe 33 keypoint 오버레이. 좌상단 `POSE OK`/`NO POSE` 라벨로 검출 상태 확인
- **🦴 캐릭터 뼈대(rig) 오버레이 표시** — GLFW 창에 캐릭터 스켈레톤을 텍스처 위에 표시

RealSense 첫 프레임 수신 실패 시 자동으로 웹캠으로 폴백합니다.

### CLI 사용

```bash
# 별도 터미널 A: 카메라 → OSC
python -m pipeline.live_pose_sender --source realsense --preview

# 별도 터미널 B: OSC → 캐릭터 렌더
python scripts/live_mirror_cli.py --char-dir output/web/<세션>/char --draw-rig
```

### 조인트 매핑

Retargeter는 총 **10개 조인트**를 실시간 구동합니다 (config: [mixamo_fff.yaml](AnimatedDrawings/examples/config/retarget/mixamo_fff.yaml)):

| 캐릭터 조인트 | BVH 뼈 (부모→자식) | MediaPipe 랜드마크 |
|---|---|---|
| torso | Hips → Spine2 | mid-hip → 어깨-힙 85% 지점 |
| neck | Hips → Head | mid-hip → 목 근사(코↔중간어깨) |
| left/right_elbow | LeftArm/RightArm → LeftForeArm/RightForeArm | ELBOW(13/14) → WRIST(15/16) |
| left/right_hand | LeftForeArm/RightForeArm → LeftHand/RightHand | WRIST(15/16) → INDEX(19/20) |
| left/right_knee | LeftUpLeg/RightUpLeg → LeftLeg/RightLeg | HIP(23/24) → KNEE(25/26) |
| left/right_foot | LeftLeg/RightLeg → LeftFoot/RightFoot | KNEE(25/26) → ANKLE(27/28) |

어깨·힙은 트렁크 회전으로 함께 갱신됩니다. MediaPipe의 얼굴·발가락 세부 랜드마크는 사용하지 않습니다.

### 성능·주의

- **캡처→렌더 지연**: 약 80~120 ms (MediaPipe 추론 + OSC UDP + 렌더 한 프레임)
- **1인 트래킹만** 지원 — 여러 명이 프레임에 잡히면 MediaPipe가 하나만 채택
- **거울 시점**: MediaPipe의 `LEFT_*`는 subject 본인 기준 왼쪽. 캐릭터가 카메라를 향해 서 있다고 가정한 거울 반사로 동작합니다
- **T-pose 시작 불필요** — Retargeter는 매 프레임 실제 조인트 사이 벡터로 방향을 재계산하므로 rest pose 캘리브레이션이 필요 없습니다

### 구현 파일

- [pipeline/live_pose_sender.py](pipeline/live_pose_sender.py) — RealSense/웹캠 + MediaPipe → OSC 브로드캐스터
- [pipeline/live_pose_receiver.py](pipeline/live_pose_receiver.py) — OSC UDP 서버(daemon 스레드) + 스레드-안전 최신 스냅샷
- [scripts/live_mirror_cli.py](scripts/live_mirror_cli.py) — 렌더 자식 프로세스 진입점 (임시 seed BVH + motion cfg 생성)
- [AnimatedDrawings/animated_drawings/controller/live_stream_controller.py](AnimatedDrawings/animated_drawings/controller/live_stream_controller.py) — `live_stream` MODE 컨트롤러. `_tick`에서 최신 스냅샷을 Retargeter에 주입
- fork 패치: [BVH.from_string()](AnimatedDrawings/animated_drawings/model/bvh.py), [Retargeter.update_from_live_landmarks()](AnimatedDrawings/animated_drawings/model/retargeter.py) (모두 `LIVE_MIRROR_PATCH:` 주석 표시)

> **AnimatedDrawings fork 패치 적용**: `AnimatedDrawings/`는 gitignore되므로 fork 수정은 [patches/animated_drawings/](patches/) 디렉터리에 원본 경로 그대로 보관되어 있습니다. `setup_env.{sh,bat}`이 clone 직후 자동으로 덮어씁니다. 기존 설치에 패치만 재적용하려면 [patches/README.md](patches/README.md) 참고.

## 다인 세션 — FaceID로 4~5명 각자 자기 캐릭터에 매칭

여러 명이 동시에 카메라 앞에서 각자의 손그림 캐릭터를 조종합니다.

### 파이프라인

```
                              ┌──────────────────────────────────┐
[D455] ──컬러 + depth (aligned)──▶│  vision 서비스 (base env, Py3.13) │
                              │                                  │
                              │  1) YOLO 11n(-pose 옵션)          │
                              │     BotSORT 다인 트래킹           │
                              │     → person bbox + yolo_tid     │
                              │                                  │
                              │  2) RTMPose ONNX (rtmpose-x)      │
                              │     N개 person crop → 17 kp       │
                              │                                  │
                              │  3) RealSense depth 정렬          │
                              │     kp 위치 5×5 median →         │
                              │     kp별 z(m)                    │
                              │                                  │
                              │  4) One Euro 스무더               │
                              │     (17 kp × x/y/z + bbox 4채널)  │
                              │                                  │
                              │  5) SCRFD + AdaFace 얼굴 인식     │
                              │     face bbox ↔ person bbox 매칭 │
                              │     신규 tid + 5초 재검증          │
                              │                                  │
                              │  6) Stable ID 시스템              │
                              │     yolo_tid → stable_id (얼굴)  │
                              │     프레임 밖 나갔다 돌아와도 유지 │
                              │                                  │
                              │  → OSC:                          │
                              │     /pose/{stable}/frame          │
                              │       (17×[x,y,c,z])              │
                              │     /face/{stable}/name           │
                              │     /session/roster               │
                              │     /session/frame_size           │
                              └────────────────┬─────────────────┘
                                               │ UDP
                              ┌────────────────▼─────────────────┐
                              │ renderer (animated_drawings env)  │
                              │  MultiPoseReceiver (auto-prune 1s)│
                              │  MultiStreamController            │
                              │    - COCO17→MP33 (depth 사용)     │
                              │    - Retargeter live update       │
                              │    - bbox 중심 x → 씬 x 매핑      │
                              │  → 단일 GLFW 창에 N명 렌더        │
                              └──────────────────────────────────┘
```

### Gradio에서 시작

1. **🎭 다인 세션 (FaceID 매칭 · 4~5명)** Accordion 열기
2. 참가자마다 **이름 + 얼굴 사진 + 손그림** 입력 (최대 5명, 빈 슬롯은 자동 스킵)
3. 설정:
   - vision env (기본 `base` — insightface + ultralytics + rtmlib 필요)
   - 카메라 소스, 재검증 주기(기본 5초), 유사도 임계값(기본 0.45)
   - **Pose backend**: `RTMPose ONNX`(권장) 또는 `YOLO-pose`
   - 🐛 카메라 프리뷰, 🦴 rig 오버레이 등 디버그 옵션
4. **▶ 다인 세션 시작** 클릭
   - 얼굴 → `conda run -n base` 로 subprocess에서 FaceDatabase 등록 (Gradio env 는 Py 3.8 이라 insightface 없음)
   - 손그림 → 전처리 + TorchServe 주석 → char 폴더 자동 생성
   - `session_config.json` 저장 후 vision + renderer 자식 프로세스 자동 기동
5. 별도 GLFW 창에 N명 캐릭터가 뜸. 카메라 앞에 등록된 사람들이 서면 각자의 캐릭터가 자기를 따라 함
6. 종료: GLFW 창의 `Q`/`ESC` 또는 UI의 **⏹ 세션 정지**

### Stable ID 시스템

YOLO의 track_id는 사람이 프레임 밖으로 나갔다 다시 오면 새 값으로 재할당됩니다. 이걸 다운스트림에 그대로 넘기면 캐릭터 매핑이 자꾸 끊기므로, sender 내부에서 **stable_id** 로 재매핑해 브로드캐스트합니다.

- 등록된 참가자 이름마다 영구 `stable_id`(1, 2, ...) 배정
- 얼굴 인식 성공 시 `yolo_tid → stable_id` 매핑을 저장
- 매 프레임 pose 는 `stable_id` 채널로 브로드캐스트 (`/pose/{stable_id}/frame`)
- 미식별 사람은 임시 `10000 + yolo_tid` 채널로 방송 → 얼굴 인식되면 stable 채널로 승격
- **결과**: 프레임 밖으로 나갔다 다시 들어와도 캐릭터 연결이 끊기지 않음

### 얼굴 인식 트리거 정책 (매 프레임 아님)

- **신규 yolo_tid 등장 시** → 얼굴 인식 1회 → stable_id 매핑
- **활성 tid는 `REVERIFY_INTERVAL`(기본 5초)마다 재검증** → BotSORT ID 스와핑 감지, 소유권 이전
- **교차 감지 시 재검증 강제**: person bbox IoU > 0.25 이면 1초 간격 재검증
- **점수 기반 얼굴↔사람 매칭**: 얼굴이 person 상단(50%) + 크기 비율(30%) + 가로 정렬(20%) 점수 최고 조합에만 할당 (교차 시 first-match 오류 방지)

### RealSense depth 로 정확한 z-order

- vision 서비스가 컬러 + depth 스트림을 함께 열고 `rs.align`으로 정렬
- 각 keypoint 픽셀 위치의 5×5 patch median 을 샘플 → 무효는 NaN
- OSC 페이로드에 kp별 z 포함 (17×4 = 74 args), 미터 단위
- controller 의 [coco17_to_mp33.py](pipeline/coco17_to_mp33.py) 가 hip depth 를 원점으로 hip-center → MediaPipe world convention (smaller z = closer to camera)
- 결과: 팔이 몸통 앞에 있으면 앞에, 뒤에 있으면 뒤에 그려짐 (깜박임 없음)
- 웹캠 모드 등 depth 없을 때는 해부학적 정적 z 오프셋 fallback

### 스무딩 (One Euro Filter)

- (17 keypoint × x, y, z) + bbox 4채널을 tid 별 독립 필터로 통과
- 파라미터: `min_cutoff=1.0`, `beta=0.007` (z 는 beta 절반)
- 사라진 tid 는 자동 prune

### 조인트 스켈레톤 변환

YOLO/RTMPose 는 COCO 17 keypoint 를 출력하는데, 우리 BVH writer 는 MediaPipe 33 을 기대합니다. [pipeline/coco17_to_mp33.py](pipeline/coco17_to_mp33.py) 가:
- 힙 중앙 원점화 + bbox 세로(=1.7m 가정) 기반 스케일링
- 손끝(MP 19,20), 발끝(MP 31,32) 는 이웃 벡터로 외삽
- z 는 실 depth (hip-center) 우선, 없으면 정적 offset fallback

### 자기완결형 FaceID · RTMPose 이식

두 라이브러리 모두 우리 저장소 내부에 소스/가중치를 이식했습니다.

- **FaceID**: [vendored/faceid/](vendored/faceid/) — SCRFD 10g + AdaFace IR-101 ONNX. 원본 커밋은 [ATTRIBUTION.md](vendored/faceid/ATTRIBUTION.md).
- **RTMPose**: [vendored/rtmpose/](vendored/rtmpose/) — 우선 `rtmlib` 캐시(`~/.cache/rtmlib/hub/checkpoints/`) 를 자동 탐색, 없으면 vendored/models/ 조회.

ONNX 가중치는 `.gitignore` 되어 있어 setup 시 다운로드/복사가 필요합니다.

### AnimatedDrawings fork 확장

새 컨트롤러 [multi_stream_controller.py](AnimatedDrawings/animated_drawings/controller/multi_stream_controller.py) 가 씬의 N개 AnimatedDrawing 을 각자의 stable_id 로 태그해 매 tick 마다 최신 pose 를 주입합니다. `patches/` 미러가 setup 에서 자동 적용됩니다.

### CLI 사용 (Gradio 없이)

```bash
# 1) 얼굴 등록 (여러 명 동시)
conda run -n base python scripts/register_faces_cli.py \
    --db-path output/multi/mysession/face_db.pkl \
    --pair "Alice" alice.jpg \
    --pair "Bob" bob.jpg

# 2) 각 참가자 손그림 → char 폴더 (기존 파이프라인)
python main.py --image alice_drawing.png --output output/multi/mysession/alice --headless

# 3) session_config.json 을 손으로 작성 (participants 배열, face_db_path 필드 필수)

# 4) vision 서비스 (base env)
conda run -n base python -m pipeline.multi_pose_sender \
    --face-db output/multi/mysession/face_db.pkl \
    --pose-backend rtmpose \
    --osc-port 9000 --preview

# 5) 렌더 (animated_drawings env)
python scripts/multi_mirror_cli.py \
    --session-config output/multi/mysession/session_config.json --draw-rig
```

### 알려진 리스크

- **track_id 스와핑**: BotSORT 가 완벽하지 않아 사람이 겹치면 ID 가 바뀔 수 있음. `REVERIFY_INTERVAL` + stable_id 시스템으로 최대 그 시간 안에 자동 정정.
- **얼굴이 완전 폐색되는 순간**: 얼굴 인식 자체가 불가능하니 재검증도 대기. 폐색이 풀리면 자동 정정.
- **웹캠 모드에서 depth 부재**: 정적 z 오프셋 fallback 이라 팔이 항상 몸통 앞에 그려짐. RealSense D455 사용 권장.
- **다인 렌더 성능**: N=5명 × 프레임당 5ms retargeter → 25ms/frame. 30fps 는 안정, 60fps 는 여유 없음.
- **얼굴 인식 임계값**: 기본 0.45. 낮추면 오인식 증가, 높이면 인식 실패 증가. 세션 조명·거리에 따라 조정.

## 주석 수동 보정 (스켈레톤·마스크 수정)

TorchServe 자동 검출이 어색한 경우(팔이 몸에 붙어 마스크가 합쳐지거나, 무릎 관절 위치가 어긋난 경우 등) **AnimatedDrawings 공식 fix_annotations Flask 앱**을 GUI/Gradio에서 직접 띄울 수 있습니다.

### tkinter GUI
1. 캡처/이미지 실행으로 char 폴더가 만들어진 후, **`주석 수정 도구 열기 (최근 세션)`** 버튼 클릭
2. 브라우저가 자동으로 http://localhost:5050 열림 — 스켈레톤 점 드래그, 마스크 윤곽 수정 후 submit
3. **`이 세션 다시 렌더`** 버튼 클릭 — 수정된 char_cfg.yaml 로 다시 렌더 (이미지 캡처/MediaPipe 추출 없이 렌더만)
4. **`수정 도구 정지`** 로 Flask 서버 종료

### Gradio 데모
1. 메인 워크플로우에서 애니메이션을 한 번 생성 (또는 `char 폴더 경로` 입력란에 수동 지정)
2. **🔧 주석 수정 도구** Accordion 펼치기 → **`수정 도구 열기`**
3. 표시된 URL을 새 탭에서 열고 보정 후 submit
4. **`✅ 수정된 주석으로 다시 렌더`** 버튼 → 결과 GIF 미리보기·다운로드
5. **`수정 도구 정지`** 로 종료

### 동작 방식 ([pipeline/annotation_fixer.py](pipeline/annotation_fixer.py))
- 자식 프로세스로 `python AnimatedDrawings/examples/fix_annotations.py <char_dir> --port 5050` 실행
- cwd 를 `AnimatedDrawings/examples` 로 지정 (Flask `template_folder='./fixer_app/'` 상대경로 때문)
- GUI/Gradio 종료 시 자동 정리 (`atexit` + `_on_close` 훅)
- 비디오 모션 세션은 `custom_motion.yaml` 을 감지해 재렌더 시 자동 재사용

## 프로젝트 구조

```
AnimatedSketch/
├── main.py                              엔트리포인트 (GUI / 헤드리스)
├── requirements.txt                     Python 의존성
├── setup_env.{bat,sh}                   환경 자동 설치
├── start_torchserve.{bat,sh}            TorchServe 기동
├── stop_torchserve.{bat,sh}             TorchServe 정지
├── capture/
│   ├── realsense_capture.py             D455 캡처 + BG 스레드 프레임 버퍼
│   └── image_preprocessor.py            원근 보정 + 정사각 크롭
├── pipeline/
│   ├── torchserve_launcher.py           TorchServe 프로세스 제어 (Docker 대체)
│   ├── torchserve_client.py             REST 클라이언트
│   ├── annotation_runner.py             image_to_annotations 래퍼
│   ├── animation_runner.py              MVC YAML 생성 + 서브프로세스 렌더 + 모션→리타겟 매핑
│   ├── pose_3d_extractor.py             MediaPipe BlazePose 3D 추출
│   ├── bvh_writer.py                    3D 키포인트 → Mixamo BVH IK 작성
│   ├── video_motion_extractor.py        비디오→BVH 오케스트레이터 + custom motion cfg 생성
│   ├── live_pose_sender.py              실시간: 카메라 + MediaPipe → OSC 브로드캐스트
│   ├── live_pose_receiver.py            실시간: OSC UDP 서버 + 스냅샷 스토어
│   ├── multi_pose_sender.py             다인: RealSense + YOLO track + RTMPose + FaceID + depth 정렬 → OSC 브로드캐스트 (stable_id 시스템)
│   ├── multi_pose_receiver.py           다인: stable_id 별 스냅샷 (auto-prune) + name 매핑
│   ├── rtmpose_onnx.py                  RTMPose ONNX(rtmlib) 얇은 어댑터
│   ├── pose_smoother.py                 One Euro filter (kp x/y/z + bbox)
│   ├── face_id_client.py                vendored/faceid 어댑터 (등록·식별)
│   ├── coco17_to_mp33.py                YOLO COCO 17 → MediaPipe 33 근사 변환 (실 depth 사용)
│   └── annotation_fixer.py              fix_annotations Flask 앱 자식 프로세스 관리
├── gui/
│   ├── main_window.py                   tkinter 메인창
│   ├── camera_preview.py                라이브 프리뷰(스레드 분리)
│   └── result_viewer.py                 GIF/MP4 재생
├── demo/
│   └── app.py                           Gradio 웹 데모
├── scripts/
│   ├── render_animation_cli.py          GLFW 렌더 자식 프로세스 진입점 (창 숨김)
│   ├── extract_bvh_cli.py               비디오→BVH 추출 자식 프로세스 진입점
│   ├── live_mirror_cli.py               실시간 미러링 렌더 자식 프로세스 진입점 (1인)
│   ├── multi_mirror_cli.py              다인 렌더 자식 프로세스 진입점 (N인)
│   ├── register_faces_cli.py            다인 세션 얼굴 등록 (base env에서 subprocess 실행)
│   ├── yolo_pose_probe.py               M2 검증: YOLO 다인 트래킹
│   ├── faceid_verify.py                 M1 검증: FaceID 등록·식별 왕복
│   └── multi_pose_e2e_probe.py          M3+M4 검증: sender + receiver E2E
├── vendored/
│   ├── faceid/                          (자기완결형) SCRFD + AdaFace + DB 소스 복사본
│   │   ├── src/                         detector/recognizer/face_db/align/utils/augmentor/landmark68
│   │   ├── models/                      ONNX 가중치 (gitignore, setup에서 배치)
│   │   └── ATTRIBUTION.md               원본 커밋 해시 명시
│   └── rtmpose/
│       ├── models/                      RTMPose ONNX (gitignore, rtmlib 캐시 사용 가능)
│       └── README.md                    다운로드 가이드
├── config/
│   ├── app_config.yaml                  앱 설정
│   └── torchserve_config.properties     TorchServe 설정
├── tests/                               단위 테스트
├── AnimatedDrawings/                    (gitignore — setup에서 clone)
├── model_store/                         (gitignore — setup에서 .mar 다운로드)
├── output/                              (gitignore — 런타임 산출물)
├── logs/                                (gitignore — TorchServe 로그)
└── tools/                               (gitignore — cloudflared 등 로컬 바이너리)
```

## 설계 포인트

### 1. Docker 제거
Meta 공식 AnimatedDrawings는 Docker Compose로 TorchServe를 기동하지만, 본 프로젝트는 [pipeline/torchserve_launcher.py](pipeline/torchserve_launcher.py)가 `torchserve` CLI를 직접 호출합니다. Java JDK 17과 Python 환경만 있으면 동작하므로 Windows에서도 제약 없이 사용 가능합니다.

### 2. GUI 스레드 안전성
- **프레임 수집**: 전용 `rs-capture` 스레드가 `wait_for_frames()`를 독점하고 최신 프레임을 락 보호 버퍼에 저장. 프리뷰와 캡처가 같은 파이프라인을 경합하지 않음.
- **프리뷰 렌더링**: BG 스레드에서 BGR→RGB·리사이즈까지 수행, 메인 스레드는 `PhotoImage` 생성만 담당.
- **TorchServe 헬스체크**: 동기 HTTP 호출을 `ts-health` 데몬 스레드로 분리.

### 3. Windows GLFW 제약 대응
AnimatedDrawings의 `render.start()`는 GLFW로 OpenGL 창을 생성하는데, Windows에서 **GLFW는 메인 스레드 외부에서 창을 만들 수 없습니다**. GUI의 워커 스레드에서 렌더를 직접 호출하면 실패하므로, [scripts/render_animation_cli.py](scripts/render_animation_cli.py)를 자식 프로세스로 실행하여 깨끗한 메인 스레드에서 GLFW가 동작하도록 분리했습니다. 또한 자식 프로세스는 `glfw.create_window`를 monkey-patch하여 `VISIBLE=False` 힌트를 주입하므로 **렌더 중 빈 창이 노출되지 않습니다**.

## 오류 해결

| 증상 | 원인 / 해결 |
|---|---|
| `java: command not found` | JDK 17 설치 후 `JAVA_HOME` 설정 및 PATH 등록 |
| `torchserve: command not found` | `conda activate animated_drawings` 먼저 실행 |
| `Empty reply from server` | 모델 로딩 중 — 20~30초 추가 대기 |
| 포트 8080 사용 중 | 기존 프로세스 종료 또는 [config/torchserve_config.properties](config/torchserve_config.properties)에서 포트 변경 |
| GUI에서 "애니메이션 렌더 실패" | 지원 6종 모션 외 사용 — 드롭다운 목록에서만 선택 |
| 웹 데모 GIF 다운로드가 PNG 한 프레임만 저장됨 | `gr.Image` 위젯 툴바 ↓ 아이콘 사용 금지 — **📥 애니메이션 GIF 다운로드** 영역에서 받기 |
| 프리뷰 멈춤 현상 | RealSense USB 3.0 직결 확인, 다른 카메라 앱 종료 |
| `.model_server.pid` PermissionError | 재기동 전 `stop_torchserve` 실행 또는 pid 파일 수동 삭제 |
| 비디오 모션이 비뚤어지거나 떨림 | 인물이 명확히 보이는 정면/측면 고정 카메라 권장. 흔들리는 핸드헬드 영상은 BlazePose 검출이 불안정 |
| "비디오에서 사람을 한 명도 검출하지 못했습니다" | 영상 첫 프레임부터 인물이 보이는지, 너무 작거나 잘리지 않았는지 확인 |
| 실시간 미러링: RealSense 프레임 timeout | 이전 세션의 좀비 sender가 카메라를 점유. `Get-Process python`으로 확인 후 종료. sender는 첫 프레임 실패 시 웹캠으로 자동 폴백 |
| 실시간 미러링: 캐릭터가 움직이지 않음 | 미리보기 창에서 `NO POSE` 라벨 확인. 인물이 화면 밖으로 나가거나 조명이 부족하면 검출 실패 |
| 실시간 미러링: 팔·다리 방향이 반대 | motion config의 `up: "+y"` 확인 ([scripts/live_mirror_cli.py](scripts/live_mirror_cli.py)). bvh_writer 좌표계와 일치해야 함 |

## 라이선스 / 크레딧

- 이 저장소의 코드는 MIT 라이선스
- [AnimatedDrawings](https://github.com/facebookresearch/AnimatedDrawings) — MIT © Meta Platforms, Inc.
- [Intel RealSense SDK](https://github.com/IntelRealSense/librealsense) — Apache 2.0
- [TorchServe](https://github.com/pytorch/serve) — Apache 2.0
- [OpenMMLab](https://openmmlab.com/) (mmdet / mmpose / mmcv) — Apache 2.0
- [MediaPipe](https://github.com/google/mediapipe) (BlazePose GHUM 3D) — Apache 2.0

## 참고

- 원본 명세서: [claude.md](claude.md)
- AnimatedDrawings 저장소는 2025-09부터 유지보수가 중단되어 버전을 고정(`v0.0.1`)하여 사용합니다.
