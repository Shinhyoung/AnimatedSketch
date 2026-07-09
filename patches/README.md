# AnimatedDrawings 라이브 미러링 패치

이 디렉터리는 실시간 미러링 기능을 위해 상위 AnimatedDrawings v0.0.1 fork에 추가·수정한 파일들을 원본 경로 그대로 담고 있습니다. `AnimatedDrawings/`는 gitignore이라 별도 관리합니다.

## 적용 방법

`setup_env.{sh,bat}`으로 AnimatedDrawings를 clone한 뒤, 이 디렉터리의 파일을 그대로 덮어씁니다.

### Linux/macOS
```bash
cp -r patches/animated_drawings/animated_drawings/* AnimatedDrawings/animated_drawings/
```

### Windows PowerShell
```powershell
Copy-Item -Recurse -Force patches\animated_drawings\animated_drawings\* AnimatedDrawings\animated_drawings\
```

## 수정된 파일 목록

| 원본 경로 | 변경 요약 |
|---|---|
| `animated_drawings/model/bvh.py` | `BVH.from_string()` 클래스메서드 추가 (in-memory BVH 로딩) |
| `animated_drawings/model/retargeter.py` | `Retargeter.update_from_live_landmarks()` 추가 + init 시 args cache |
| `animated_drawings/controller/controller.py` | `live_stream`, `multi_stream` MODE 팩토리 등록 |
| `animated_drawings/controller/live_stream_controller.py` | 1인 실시간 컨트롤러 (OSC 폴링 + 프레임 재계산) |
| `animated_drawings/controller/multi_stream_controller.py` | 다인 컨트롤러 (name↔tid 매핑, N인 캐릭터 각각 구동) |
| `animated_drawings/config.py` | 모드 화이트리스트에 `live_stream` / `multi_stream` 추가 + OSC/PARTICIPANT_NAMES 파라미터 파싱 |
| `animated_drawings/mvc_base_cfg.yaml` | `OSC_HOST` / `OSC_PORT` 기본값 추가 |

모든 변경 지점은 `# LIVE_MIRROR_PATCH:` 주석으로 표시되어 있습니다.
