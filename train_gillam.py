import sys
import os
import numpy as np
import pandas as pd
import pickle

# 부모 디렉토리의 common 모듈을 불러오기 위함
sys.path.append('')
from common.time_layers import TimeEmbedding, TimeLSTM, TimeAffine
from common.layers import Affine, SigmoidWithLoss
from common.optimizer import Adam
from common.trainer import RnnlmTrainer
from utils import extract_utterances

# ==========================================================
# 1. 하이퍼파라미터 및 설정
# ==========================================================
MAX_LENGTH = 50  # 문장 최대 길이 (너무 길면 자름)
VOCAB_SIZE = 0  # 데이터 로드 후 결정
WORDVEC_SIZE = 100  # 임베딩 차원
HIDDEN_SIZE = 128  # LSTM 은닉층 차원
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 20


# ==========================================================
# 2. 데이터 전처리 클래스
# ==========================================================
class DataLoader:
    def __init__(self):
        self.word_to_id = {'<PAD>': 0, '<UNK>': 1}
        self.id_to_word = {0: '<PAD>', 1: '<UNK>'}
        self.vocab_set = set()

    def build_vocab(self, csv_path):
        df = pd.read_csv(csv_path)
        print(f"Building vocab from {csv_path}...")

        for _, row in df.iterrows():
            # [수정] CSV의 'filename' 컬럼 사용
            file_path = row['filename']

            # 경로가 올바른지 확인 (디버깅용)
            if not os.path.exists(file_path):
                # 혹시 경로 구분자가 문제일 경우를 대비해 replace
                file_path = file_path.replace('/', os.sep)

            if not os.path.exists(file_path):
                # 그래도 없으면 스킵하고 경고 출력 (너무 많이 뜨면 경로 문제임)
                # print(f"Warning: File not found {file_path}")
                continue

            # CHI(아동)의 발화만 추출
            try:
                utts = extract_utterances(file_path, ["CHI"])
                for utt in utts:
                    words = utt.clean_text.split()
                    for w in words:
                        self.vocab_set.add(w)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

        # 사전 등록
        for w in self.vocab_set:
            if w not in self.word_to_id:
                new_id = len(self.word_to_id)
                self.word_to_id[w] = new_id
                self.id_to_word[new_id] = w

        global VOCAB_SIZE
        VOCAB_SIZE = len(self.word_to_id)
        print(f"Vocab Size: {VOCAB_SIZE}")

    def load_data(self, csv_path):
        df = pd.read_csv(csv_path)
        x_data = []
        t_data = []  # SLI=1, TD=0

        for _, row in df.iterrows():
            # [수정] CSV의 'filename' 컬럼 사용
            file_path = row['filename']

            if not os.path.exists(file_path):
                file_path = file_path.replace('/', os.sep)

            if not os.path.exists(file_path):
                continue

            label_str = row['group']  # SLI or TD

            # 라벨 인코딩
            label = 1 if label_str == 'SLI' else 0

            # 발화 합치기
            full_text = []
            try:
                utts = extract_utterances(file_path, ["CHI"])
                for utt in utts:
                    full_text.extend(utt.clean_text.split())
            except:
                continue

            # ID 변환
            ids = [self.word_to_id.get(w, 1) for w in full_text]  # 1 is UNK

            # 데이터가 비어있으면 스킵
            if len(ids) == 0:
                continue

            # Padding / Truncating
            if len(ids) > MAX_LENGTH:
                ids = ids[:MAX_LENGTH]
            else:
                ids = ids + [0] * (MAX_LENGTH - len(ids))  # 0 is PAD

            x_data.append(ids)
            t_data.append(label)

        return np.array(x_data), np.array(t_data).reshape(-1, 1)

# ==========================================================
# 3. 모델 정의 (Numpy Only)
# ==========================================================
class SLIClassifier:
    def __init__(self, vocab_size, wordvec_size, hidden_size):
        V, D, H = vocab_size, wordvec_size, hidden_size
        rn = np.random.randn

        # 가중치 초기화
        embed_W = (rn(V, D) / 100).astype('f')
        lstm_Wx = (rn(D, 4 * H) / np.sqrt(D)).astype('f')
        lstm_Wh = (rn(H, 4 * H) / np.sqrt(H)).astype('f')
        lstm_b = np.zeros(4 * H).astype('f')
        affine_W = (rn(H, 1) / np.sqrt(H)).astype('f')
        affine_b = np.zeros(1).astype('f')

        # 레이어 생성
        self.layers = [
            TimeEmbedding(embed_W),
            TimeLSTM(lstm_Wx, lstm_Wh, lstm_b, stateful=False),
            Affine(affine_W, affine_b)
        ]
        self.loss_layer = SigmoidWithLoss()

        self.params, self.grads = [], []
        for layer in self.layers:
            self.params += layer.params
            self.grads += layer.grads

        # [수정] LSTM 출력을 저장할 변수 초기화
        self.lstm_output = None

    def forward(self, xs, ts):
        # 1. Embedding
        xs = self.layers[0].forward(xs)

        # 2. LSTM
        # [수정] LSTM의 출력(모든 시각의 은닉 상태)을 클래스 변수에 저장
        self.lstm_output = self.layers[1].forward(xs)  # (N, T, H)

        # 3. Last Step Pooling
        # 저장된 출력에서 마지막 시점 가져오기
        h_last = self.lstm_output[:, -1, :]  # (N, H)

        # 4. Affine
        score = self.layers[2].forward(h_last)  # (N, 1)

        loss = self.loss_layer.forward(score, ts)
        return loss

    def backward(self, dout=1):
        dout = self.loss_layer.backward(dout)
        dout = self.layers[2].backward(dout)  # (N, H)

        # Pooling 역전파
        # [수정] 레이어 내부 변수(hs) 대신 저장해둔 self.lstm_output의 형상을 사용
        N, T, H = self.lstm_output.shape
        dhs = np.zeros((N, T, H), dtype='f')
        dhs[:, -1, :] = dout

        dout = self.layers[1].backward(dhs)
        dout = self.layers[0].backward(dout)
        return dout

    def predict(self, xs):
        xs = self.layers[0].forward(xs)
        xs = self.layers[1].forward(xs)  # 여기도 xs가 LSTM 출력임
        h_last = xs[:, -1, :]
        score = self.layers[2].forward(h_last)
        return 1 / (1 + np.exp(-score))


# ==========================================================
# 4. 메인 실행부
# ==========================================================
if __name__ == "__main__":
    from common.util import clip_grads  # 기울기 클리핑 함수 임포트
    import pickle

    # 1. 설정
    train_csv = "split/gillam_train.csv"
    dev_csv = "split/gillam_dev.csv"
    test_csv = "split/gillam_test.csv"  # 테스트셋 경로

    # 2. 데이터 로드 및 전처리
    loader = DataLoader()
    loader.build_vocab(train_csv)  # 단어장 생성

    x_train, t_train = loader.load_data(train_csv)
    x_dev, t_dev = loader.load_data(dev_csv)

    print(f"Train: {x_train.shape}, Dev: {x_dev.shape}")

    # 3. 모델 및 옵티마이저 설정
    # 학습률을 조금 낮춰서(0.001 -> 0.0005) 발산을 막습니다.
    LEARNING_RATE = 0.0005
    model = SLIClassifier(VOCAB_SIZE, WORDVEC_SIZE, HIDDEN_SIZE)
    optimizer = Adam(lr=LEARNING_RATE)

    # 4. 학습 루프
    max_iters = len(x_train) // BATCH_SIZE
    best_acc = 0.0

    for epoch in range(EPOCHS):
        # Shuffle
        idx = np.arange(len(x_train))
        np.random.shuffle(idx)
        x_train = x_train[idx]
        t_train = t_train[idx]

        total_loss = 0
        loss_count = 0

        for i in range(max_iters):
            batch_x = x_train[i * BATCH_SIZE: (i + 1) * BATCH_SIZE]
            batch_t = t_train[i * BATCH_SIZE: (i + 1) * BATCH_SIZE]

            loss = model.forward(batch_x, batch_t)
            model.backward()

            # [중요] 기울기 클리핑 추가 (RNN 계열 필수)
            clip_grads(model.grads, max_norm=5.0)

            optimizer.update(model.params, model.grads)

            total_loss += loss
            loss_count += 1

        avg_loss = total_loss / loss_count

        # Validation 평가
        preds = model.predict(x_dev)
        predicted_labels = (preds > 0.5).astype(int)
        accuracy = np.mean(predicted_labels == t_dev)

        print(f"| Epoch {epoch + 1} | Loss {avg_loss:.4f} | Dev Acc: {accuracy:.4f}")

        # Best Model 저장
        if accuracy > best_acc:
            best_acc = accuracy
            print(f"   >>> Best Accuracy Updated! Saving model...")
            with open("best_model.pkl", "wb") as f:
                pickle.dump(model.params, f)

    print(f"학습 종료. 최고 정확도: {best_acc:.4f}")

    # ==========================================================
    # 5. 최종 Test Set 예측 및 저장
    # ==========================================================
    print("\n[Test Set 예측 시작]")

    # Best Model 파라미터 로드
    with open("best_model.pkl", "rb") as f:
        best_params = pickle.load(f)
        # 파라미터 덮어쓰기 (조금 무식하지만 확실한 방법)
        # model.params는 리스트이므로 각 요소를 복사해야 함
        for i, param in enumerate(best_params):
            model.params[i][...] = param

    # 테스트 데이터 로드 (라벨이 없거나 의미 없을 수 있지만 포맷 맞추기 위해 load_data 사용)
    # 실제 평가시에는 test_csv의 group 컬럼이 정답이거나, 비어있을 수 있음.
    # 여기서는 load_data가 라벨을 읽으려 시도하므로, 에러 방지를 위해 try-except나 확인 필요
    # 보통 과제용 test.csv에는 group이 있을 수도, 없을 수도 있습니다.

    try:
        x_test, t_test = loader.load_data(test_csv)

        test_preds = model.predict(x_test)
        test_labels = (test_preds > 0.5).astype(int)

        # 정확도 계산 (정답이 있는 경우)
        if len(t_test) > 0:
            test_acc = np.mean(test_labels == t_test)
            print(f"Test Accuracy (Self-Check): {test_acc:.4f}")

        # 결과 저장 (submission.csv)
        # 형식: filename, prediction (SLI or TD)
        test_df = pd.read_csv(test_csv)
        results = []
        for i, pred in enumerate(test_labels):
            label_str = "SLI" if pred == 1 else "TD"
            results.append(label_str)

        # 결과를 DataFrame에 추가하거나 새로 만듦
        output_df = pd.DataFrame({
            'filename': test_df['filename'] if 'filename' in test_df else range(len(results)),
            'prediction': results
        })

        output_df.to_csv("submission.csv", index=False)
        print("submission.csv 저장 완료!")

    except Exception as e:
        print(f"테스트 셋 처리 중 오류 발생: {e}")
        print("CSV 파일 경로 등을 확인해주세요.")