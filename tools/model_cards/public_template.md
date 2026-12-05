# 한국어 대화 인명 탐지 모델 (공개 배포용)

재배포가 허용된 자료만으로 학습한 인명 탐지 모델이다. 비식별화 라이브러리(kodeid)에서 쓴다.

```python
from kodeid import Deidentifier
d = Deidentifier.from_file("이 파일.kodeid")
d.mask(["민수야 내일 와", "번호 010-1234-5678"])
```

## 학습 자료와 이용 조건

- (학습에 쓴 자료와 각 자료의 이용 조건을 적는다. 예: KLUE-NER CC BY-SA 4.0)
- 국립국어원 모두의 말뭉치, AI Hub 자료, 실제 대화는 쓰지 않았다.

## 성능

- (이 모델로 직접 잰 값만 적는다)
