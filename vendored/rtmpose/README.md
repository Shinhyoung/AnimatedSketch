# Vendored RTMPose ONNX

우리 저장소는 RTMPose ONNX 파일을 직접 담지 않습니다(수십~수백 MB, 라이선스). 두 경로 중 하나로 배치하면 [pipeline/rtmpose_onnx.py](../../pipeline/rtmpose_onnx.py)가 자동 인식합니다:

1. `vendored/rtmpose/models/<파일명>.onnx` 로 직접 복사
2. `rtmlib` 패키지가 자동으로 다운로드한 `~/.cache/rtmlib/hub/checkpoints/rtmpose-*.onnx` 사용 (기본 경로)

## 지원 모델 (권장 순위)

| 모델 | 입력 크기 | 크기 | AP (COCO) | 속도 (GPU) | 비고 |
|---|---|---|---|---|---|
| **rtmpose-x** (body7) | 384×288 | 260MB | 79% | ~10ms/person | 최고 정확도. 이미 rtmlib 캐시에 있으면 자동 사용 |
| rtmpose-m (body7) | 256×192 | 68MB | 74% | ~4ms/person | 균형 |
| rtmpose-s (body7) | 256×192 | 18MB | 69% | ~3ms/person | 빠름 |

## 수동 다운로드

- 공식: https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose
- rtmlib 자동 다운로드가 실패하면 위 링크에서 body7 ONNX 파일을 직접 받아 이 폴더에 넣으세요.

## 라이선스

RTMPose는 Apache 2.0. 배포 시 원본 라이선스·저작자 명시 필요.
