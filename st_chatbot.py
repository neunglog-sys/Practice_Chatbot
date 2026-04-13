import streamlit as st
from streamlit_chat import message
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. 모델 캐싱 (앱이 재실행되어도 한 번만 로드)
@st.cache_resource
def cached_model():
    model = SentenceTransformer('jhgan/ko-sroberta-multitask')
    return model

# 2. 데이터셋 및 임베딩 로드 캐싱
# ✅ 수정: parse_embedding 제거 → CSV에서 사람문장1 텍스트를 읽어 임베딩 생성
@st.cache_resource
def get_dataset():
    df = pd.read_csv('aihub_dataset_total.csv')

    model = cached_model()
    embeddings = model.encode(
        df['사람문장1'].tolist(),
        batch_size=256,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    # L2 정규화 (유사도 계산 속도 극대화용)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    dataset_embeddings = embeddings / norms

    return df, dataset_embeddings

# 앱 실행 시 캐싱된 자원 불러오기
model = cached_model()
df, dataset_embeddings = get_dataset()

# UI 설정
st.header('심리상담 챗봇')

# 세션 상태 초기화 (대화 기록 보존용)
if 'generated' not in st.session_state:
    st.session_state['generated'] = []

if 'past' not in st.session_state:
    st.session_state['past'] = []

# 사용자 입력 폼
with st.form('form', clear_on_submit=True):
    user_input = st.text_input('당신: ', '')
    submitted = st.form_submit_button('전송')

if submitted and user_input:
    # 사용자 입력 인코딩 및 L2 정규화
    query_embedding = model.encode(user_input)
    query_norm = np.linalg.norm(query_embedding) + 1e-10
    query_normalized = query_embedding / query_norm

    # 넘파이 행렬 내적을 통한 전체 데이터 초고속 코사인 유사도 계산
    similarities = np.dot(dataset_embeddings, query_normalized)

    # 가장 유사도가 높은 응답 추출
    best_index = np.argmax(similarities)
    answer = df.iloc[best_index]['시스템문장1']

    st.session_state.generated.append(answer)
    st.session_state.past.append(user_input)

# 대화 내용 출력
for i in range(len(st.session_state['past'])):
    message(st.session_state['past'][i], is_user=True, key=str(i) + '_user')

    if len(st.session_state['generated']) > i:
        st.markdown(
            f"<div style='background-color: #333333; color: white; padding: 10px; border-radius: 5px; margin-bottom: 10px;'><b>Bot:</b> {st.session_state['generated'][i]}</div>",
            unsafe_allow_html=True
        )
