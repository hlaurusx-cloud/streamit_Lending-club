import streamlit as st
import pandas as pd
import numpy as np
import joblib
import statsmodels.api as sm 
import re 
import plotly.graph_objects as go # Plotly 라이브러리 추가

# --- 1. 전역 설정 및 제목 디자인 ---
st.set_page_config(
    page_title="Lending Club 신용평가",
    layout="wide", 
    initial_sidebar_state="expanded"
)

# Markdown/HTML을 사용한 제목 디자인
st.markdown("""
    <div style="background-color: #0077B6; padding: 15px; border-radius: 10px; box-shadow: 2px 2px 10px rgba(0,0,0,0.1);">
        <h1 style="color: white; text-align: center; margin: 0;">
            📈 Lending Club 신용 평가 시스템
        </h1>
    </div>
    """, 
    unsafe_allow_html=True
)
st.markdown('---')


# --- 2. 모델 및 특징 로드 함수 (캐시 설정 변경) ---
@st.cache_resource(show_spinner=False) # 캐시 사용 (스피너는 표시하지 않음)
def load_assets():
    """모델과 특징 목록을 로드 (앱 실행 시 단 한 번만 실행)"""
    try:
        model = joblib.load('lending_club_model_fixed.pkl')
        model_features = joblib.load('model_features.pkl')
        return model, model_features
    except FileNotFoundError:
        st.error("🚨 모델 파일이 누락되었습니다. 'lending_club_model_fixed.pkl' 및 'model_features.pkl' 파일이 동일 폴더에 있는지 확인하세요.")
        st.stop()
    except Exception as e:
        st.error(f"🚨 리소스 로드 실패: {e}")
        st.stop()

# --- 3. 입력 데이터 전처리 함수 ---
def preprocess_data(input_df: pd.DataFrame, model_features: list) -> pd.DataFrame:
    """사용자 입력 데이터를 모델이 처리할 수 있는 형식으로 변환합니다."""
    
    # 1. 수치 특징 전처리
    if 'int_rate' in input_df.columns:
        input_df['int_rate'] = input_df['int_rate'].astype(str).str.replace('%', '').astype(float) / 100
        
    if 'term' in input_df.columns:
        input_df['term'] = input_df['term'].astype(str).str.replace(' months', '').astype(int)
        
    if 'emp_length' in input_df.columns:
        emp_mapping = {'< 1 year': 0.5, '10+ years': 10.0, '9 years': 9.0, '8 years': 8.0, 
                       '7 years': 7.0, '6 years': 6.0, '5 years': 5.0, '4 years': 4.0, 
                       '3 years': 3.0, '2 years': 2.0, '1 year': 1.0, 'n/a': np.nan }
        input_df['emp_length'] = input_df['emp_length'].map(emp_mapping).fillna(0)
        
    # 2. 범주형 특징 One-Hot Encoding
    categorical_cols = ['grade', 'home_ownership', 'purpose'] 
    input_df = pd.get_dummies(input_df, columns=categorical_cols, drop_first=False) 
    
    # 3. 모델 특징 목록과 일치화
    final_data = pd.DataFrame(0, index=[0], columns=model_features)
    
    for col in final_data.columns:
        if col in input_df.columns:
            final_data[col] = input_df[col].iloc[0]
            
    # 4. 절편 (Intercept) 추가
    if 'Intercept' in model_features and 'Intercept' not in final_data.columns:
        final_data['Intercept'] = 1.0
        
    # 5. 최종 정렬
    final_data = final_data[model_features]
            
    return final_data

# --- 4. 특징 중요도 (계수) 추출 함수 ---
def get_top_features_from_model(model, top_n=5):
    """
    Statsmodels Logit 모델의 계수(coefficients)를 기반으로 
    부도 예측에 가장 큰 영향을 미치는 상위 특징을 추출합니다.
    """
    if hasattr(model, 'params'):
        # 계수(params)를 절대값 기준으로 내림차순 정렬
        coefs = model.params.drop('Intercept', errors='ignore') # 절편 제외
        top_features = coefs.abs().sort_values(ascending=False).head(top_n).index.tolist()
        
        feature_list = []
        for feature in top_features:
            # 계수의 부호에 따라 위험 증가/감소 요인을 판단
            sign = "감소" if coefs[feature] < 0 else "증가"
            
            # 사용자 친화적인 특징 이름으로 변경 (예시)
            if feature.startswith('grade_'):
                display_name = f"대출 등급 ({feature.split('_')[1]})"
            elif feature == 'int_rate':
                display_name = "적용 희망 금리"
            elif feature == 'dti':
                display_name = "부채-소득 비율 (DTI)"
            elif feature == 'loan_amnt':
                display_name = "대출 요청 금액"
            elif feature == 'annual_inc':
                display_name = "연간 소득"
            else:
                display_name = feature
            
            feature_list.append((display_name, sign))
            
        return feature_list
    return []

# 🌟 신용 점수 게이지 차트 생성 함수 (Plotly)
def create_gauge_chart(score, color, risk_level_short):
    """Plotly를 사용하여 도넛 형태의 신용 점수 게이지 차트를 생성합니다."""
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        # 폰트 크기 18px -> 14px로 축소
        title = {'text': f"<span style='color:{color}; font-size: 14px;'>신용 점수 ({risk_level_short} 등급)</span>", 'font': {'size': 16}}, 
        number = {'suffix': "점", 'font': {'color': color, 'size': 35}}, # 점수 숫자 크기도 약간 축소
        gauge = {
            'axis': {'range': [0, 1000], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color, 'thickness': 0.25}, # 점수 바의 색상
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 500], 'color': '#FAE0E0'},
                {'range': [500, 650], 'color': '#FFEEDD'},
                {'range': [650, 800], 'color': '#FFFFE0'},
                {'range': [800, 900], 'color': '#E0FFFF'},
                {'range': [900, 1000], 'color': '#EEFFEE'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': score
            }
        }
    ))
    
    # 🌟 차트 높이 200 -> 150으로 축소
    fig.update_layout(
        height=150, 
        margin=dict(l=10, r=10, t=20, b=10),
        font={'color': "black"}
    )
    return fig


# --- 5. Streamlit UI 및 메인 함수 ---
def main():
    
    # 🌟 모델 캐시 초기화 버튼
    if st.sidebar.button("🔄 모델 캐시 초기화 및 재시작", help="모델을 다시 로드하고 앱을 재실행합니다."):
        st.cache_resource.clear()
        st.rerun()

    model, model_features = load_assets()

    st.sidebar.header('📝 대출 신청 정보 입력')
    
    # --- 사이드바 그룹 입력 (UI) ---
    with st.sidebar.expander("💼 재무 정보 ", expanded=True):
        loan_amnt = st.slider('대출 요청 금액 ', 1000, 40000, 10000)
        int_rate_float = st.number_input('희망 금리 (%) ', 5.0, 30.0, 7.97, step=0.01)
        annual_inc = st.number_input('연간 소득 ', 10000.0, 500000.0, 50000.0, step=1000.0)
        dti = st.number_input('부채-소득 비율 ', 0.0, 50.0, 15.0, step=0.1)
        installment = st.number_input('월 할부금 ', 50.0, 1500.0, 300.0, step=10.0)
        int_rate_str = f'{int_rate_float}%' 

    with st.sidebar.expander("👤 신청자 및 대출 상세 정보 "):
        term_str = st.selectbox('상환 기간 ', ('6 months','12 months','36 months', '60 months'))
        grade = st.selectbox('대출 등급 ', ('A', 'B', 'C', 'D', 'E', 'F', 'G'))
        home_ownership = st.selectbox('주거 형태 ', ('MORTGAGE', 'RENT', 'OWN', 'OTHER'))
        purpose = st.selectbox('대출 목적 ', ('debt_consolidation', 'credit_card', 'home_improvement', 'other'))
        emp_length_str = st.selectbox('고용 기간 ', ('10+ years', '2 years', '5 years', '1 year', '< 1 year', 'n/a'))
    
    # --- 예측 버튼 ---
    st.sidebar.markdown('---') 
    
    # 예측 버튼을 누르면 내부 로직 실행
    if st.sidebar.button('🚀 부도 위험 예측 실행', type="primary"): 
        
        # 1. 사용자 입력 결합
        input_data = {
            'loan_amnt': [loan_amnt], 'int_rate': [int_rate_str], 'term': [term_str],
            'grade': [grade], 'annual_inc': [annual_inc], 'dti': [dti],
            'home_ownership': [home_ownership], 'purpose': [purpose],
            'installment': [installment], 'emp_length': [emp_length_str]
        }
        input_df = pd.DataFrame(input_data)
        
        # 2. 전처리
        with st.spinner('데이터 전처리 및 예측 중...'):
            processed_data = preprocess_data(input_df, model_features)
        
        # 3. 예측 실행
        try:
            prediction_prob = model.predict(processed_data)[0]
            default_prob_percent = round(prediction_prob * 100, 2)
            
            # 신용 점수 계산 로직
            credit_score = int(1000 - (prediction_prob * 1000))
            
            # --- 점수 및 등급 기반 분석 적용 ---
            
            # 위험도 임계값 정의 (점수 기준)
            SCORE_VH = 500 # E 등급 (50% 확률)
            SCORE_H = 650  # D 등급 (35% 확률)
            SCORE_M = 800  # C 등급 (20% 확률)
            SCORE_L = 900  # B 등급 (10% 확률)
            
            # 5단계 위험 등급 분류 (점수 기준)
            if credit_score <= SCORE_VH:
                risk_level = f"E 등급 (매우 높음 🔴)"
                risk_level_short = "E"
                risk_advice = "🚨 **즉시 거절**을 권고합니다. 심각한 위험입니다."
                risk_color = "#8B0000"
            elif credit_score <= SCORE_H:
                risk_level = f"D 등급 (높음 🟠)"
                risk_level_short = "D"
                risk_advice = "⚠️ **심층 검토가 필수**입니다. 위험도가 높아 거절을 권고합니다."
                risk_color = "#FF8C00"
            elif credit_score <= SCORE_M:
                risk_level = f"C 등급 (보통 🟡)"
                risk_level_short = "C"
                risk_advice = "➡️ **조건부 승인 가능**. 추가 담보 또는 자료를 요청할 수 있습니다."
                risk_color = "#FFD700"
            elif credit_score <= SCORE_L:
                risk_level = f"B 등급 (낮음 🔵)"
                risk_level_short = "B"
                risk_advice = "👍 **승인 가능성이 높습니다**. 표준 조건으로 진행을 권고합니다."
                risk_color = "#1E90FF"
            else:
                risk_level = f"A 등급 (매우 낮음 🟢)"
                risk_level_short = "A"
                risk_advice = "✅ **우량 고객**. 우대 조건으로 승인을 고려할 수 있습니다."
                risk_color = "#32CD32"

            # 🌟 예측 결과 섹션 표시
            st.markdown('## 📊 위험 분석 요약')
            # 레이아웃 조정: 게이지 차트(2), 부도 확률 및 등급(1), 상세 의견(1.5)
            col1, col2, col3 = st.columns([2, 1, 1.5]) 
            
            # Col 1: 신용 점수 (게이지 차트) - 가장 큰 비중
            with col1:
                st.markdown(f'<p style="font-size: 16px; color: black; margin-bottom: 0;">예상 신용 점수</p>', unsafe_allow_html=True)
                gauge_fig = create_gauge_chart(credit_score, risk_color, risk_level_short)
                st.plotly_chart(gauge_fig, use_container_width=True, config={'displayModeBar': False})
            
            # Col 2: 예상 부도 확률 & 등급 - 오른쪽 상단 핵심 메트릭
            with col2:
                # 1. 예상 부도 확률 메트릭
                st.metric(
                    label="예상 부도 확률 (%)", 
                    value=f"{default_prob_percent}%",
                    delta_color="off"
                )
                # 2. 등급을 명확히 표시
                st.markdown(f'<p style="font-size: 16px; color: black; margin-top: 20px; margin-bottom: 0;">예측 위험 등급</p>', unsafe_allow_html=True)
                st.markdown(f'## <span style="color:{risk_color};">{risk_level_short} 등급</span>', unsafe_allow_html=True)

            
            # Col 3: 검토 의견 - 오른쪽 하단 상세 정보
            with col3:
                st.markdown(f'<p style="font-size: 16px; color: black; margin-bottom: 0;">대출 심사 의견</p>', unsafe_allow_html=True)
                # Expander를 기본적으로 펼쳐진 상태로 설정
                with st.expander(f"자세히 보기 ({risk_level})", expanded=True): 
                    st.markdown(risk_advice)
                    st.write(f"（점수 기준: {SCORE_VH}점 이하: E등급, {SCORE_H}점 이하: D등급, {SCORE_M}점 이하: C등급, {SCORE_L}점 이하: B등급）")
                
            st.markdown('---')
            
            # 💡 예측 설명 및 주요 특징 분석 섹션 (유지)
            st.subheader("💡 예측 설명 및 주요 특징 분석")
            
            # 특징(1)과 재무정보(1)로 분할
            chart_col1, chart_col2 = st.columns([1, 1]) 
            
            # 5. 모델 계수를 기반으로 상위 특징 추출 
            top_features = get_top_features_from_model(model, top_n=5)
            
            with chart_col1:
                st.info("⭐ **예측 결과에 가장 크게 기여한 특징 (상위 5개)**")
                # 추출된 특징 목록을 기반으로 점수 변화 요인 표시
                if top_features:
                    for i, (name, sign) in enumerate(top_features):
                        if sign == "증가":
                            icon = "⬆️"
                            color = "red"
                            detail = f"({sign} 요인: 위험 증가)"
                        else:
                            icon = "⬇️"
                            color = "green"
                            detail = f"({sign} 요인: 위험 감소)"
                            
                        # 마크다운을 사용하여 깔끔하게 목록 표시
                        st.markdown(f"**{i+1}. {name}** <span style='color:{color}'>{icon}</span> {detail}", unsafe_allow_html=True)
                else:
                    st.warning("모델 계수 정보가 없어 특징 중요도를 표시할 수 없습니다.")


            with chart_col2:
                st.info("📊 **신청자 주요 재무 정보 (상대 비교)**")
                # 사용자 입력 값의 상대적인 크기를 보여주는 막대 그래프 재활용
                st.bar_chart(
                    pd.Series([loan_amnt / 40000, dti / 50, annual_inc / 500000], 
                                index=["대출 금액 비율", "DTI 비율", "소득 비율"])
                )


        except Exception as e:
            st.error(f"⚠️ 예측 중 오류 발생: {e}")
            st.exception(e)
            
    # 버튼을 누르기 전에는 메인 섹션에 안내 메시지를 표시합니다.
    else:
        st.info("👈 사이드바에 대출 신청 정보를 입력하고 '🚀 부도 위험 예측 실행' 버튼을 눌러주세요.")

if __name__ == '__main__':
    main()
