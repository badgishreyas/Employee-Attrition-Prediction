# app.py - CORRECTED VERSION WITH PROPER RISK ASSESSMENT
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings('ignore', category=InconsistentVersionWarning)

# Page settings
st.set_page_config(
    page_title="Employee Attrition Predictor", 
    page_icon="💼", 
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f5f7fa;
    }
    .stButton>button {
        width: 100%;
        background-color: #2A4D9B !important;
        color: white !important;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        border: none;
        font-size: 16px;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #1d3670 !important;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .risk-high {
        background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
        padding: 2rem;
        border-radius: 12px;
        border-left: 5px solid #f44336;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .risk-low {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        padding: 2rem;
        border-radius: 12px;
        border-left: 5px solid #4caf50;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .risk-medium {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        padding: 2rem;
        border-radius: 12px;
        border-left: 5px solid #ff9800;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    h1 {
        color: #2A4D9B !important;
    }
</style>
""", unsafe_allow_html=True)

# Load model components
@st.cache_resource
def load_models():
    try:
        model = pickle.load(open("model.pkl", "rb"))
        scaler = pickle.load(open("scaler.pkl", "rb"))
        features = pickle.load(open("features_list.pkl", "rb"))
        label_encoders = pickle.load(open("label_encoders.pkl", "rb"))
        return model, scaler, features, label_encoders
    except FileNotFoundError:
        return None, None, None, None

model, scaler, features, label_encoders = load_models()

if model is None:
    st.error("⚠️ Model files not found! Please run the training notebook first.")
    st.stop()

# Header
st.markdown("<h1 style='text-align:center;'>💼 Employee Attrition Predictor</h1>", 
            unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color: #666;'>Predict employee turnover risk using machine learning</p>", 
            unsafe_allow_html=True)
st.markdown("---")

# Input Form
with st.form("employee_form"):
    st.subheader("👤 Personal & Job Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        Age = st.number_input("Age", 18, 60, 35)
        Gender = st.selectbox("Gender", ["Male", "Female"])
        MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"], index=1)
        Education = st.slider("Education (1=Low, 5=High)", 1, 5, 3)
    
    with col2:
        Department = st.selectbox("Department", 
            ["Research & Development", "Sales", "Human Resources"])
        JobRole = st.selectbox("Job Role", [
            "Sales Executive", "Research Scientist", "Laboratory Technician",
            "Manufacturing Director", "Healthcare Representative", "Manager",
            "Sales Representative", "Research Director", "Human Resources"
        ], index=1)
        JobLevel = st.slider("Job Level", 1, 5, 2)
        MonthlyIncome = st.number_input("Monthly Income ($)", 1000, 20000, 6500, step=100)
    
    with col3:
        DistanceFromHome = st.number_input("Distance From Home (km)", 1, 30, 7)
        YearsAtCompany = st.number_input("Years At Company", 0, 40, 7)
        YearsInCurrentRole = st.number_input("Years In Current Role", 0, 20, 4)
        NumCompaniesWorked = st.number_input("Number of Companies Worked", 0, 10, 2)
    
    st.markdown("---")
    st.subheader("😊 Satisfaction & Work-Life Balance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        JobSatisfaction = st.slider("Job Satisfaction", 1, 4, 3,
            help="1=Low, 2=Medium, 3=High, 4=Very High")
    with col2:
        EnvironmentSatisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
    with col3:
        RelationshipSatisfaction = st.slider("Relationship Satisfaction", 1, 4, 3)
    with col4:
        WorkLifeBalance = st.slider("Work-Life Balance", 1, 4, 3)
    
    st.markdown("---")
    st.subheader("💼 Work Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        BusinessTravel = st.selectbox("Business Travel", 
            ["Non-Travel", "Travel_Rarely", "Travel_Frequently"], index=1)
        OverTime = st.selectbox("Works Overtime?", ["No", "Yes"])
        JobInvolvement = st.slider("Job Involvement", 1, 4, 3)
    
    with col2:
        TotalWorkingYears = st.number_input("Total Working Years", 0, 40, 12)
        YearsSinceLastPromotion = st.number_input("Years Since Last Promotion", 0, 15, 2)
        YearsWithCurrManager = st.number_input("Years With Current Manager", 0, 20, 3)
    
    with col3:
        TrainingTimesLastYear = st.number_input("Trainings Last Year", 0, 10, 3)
        PercentSalaryHike = st.number_input("Last Salary Hike (%)", 11, 25, 15)
        PerformanceRating = st.slider("Performance Rating", 3, 4, 3)
    
    st.markdown("---")
    st.subheader("📚 Additional Information")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        EducationField = st.selectbox("Education Field", [
            "Life Sciences", "Medical", "Marketing", 
            "Technical Degree", "Other", "Human Resources"
        ])
    with col2:
        StockOptionLevel = st.slider("Stock Option Level", 0, 3, 1)
    with col3:
        HourlyRate = st.number_input("Hourly Rate ($)", 30, 100, 65)
    with col4:
        DailyRate = st.number_input("Daily Rate ($)", 100, 1500, 800)
    
    MonthlyRate = st.number_input("Monthly Rate ($)", 2000, 27000, 14000)
    
    st.markdown("---")
    submit = st.form_submit_button("🔍 Predict Attrition Risk")

# Prediction Logic
if submit:
    with st.spinner("Analyzing employee data..."):
        # Create input dictionary
        input_data = {
            "Age": Age,
            "BusinessTravel": BusinessTravel,
            "DailyRate": DailyRate,
            "Department": Department,
            "DistanceFromHome": DistanceFromHome,
            "Education": Education,
            "EducationField": EducationField,
            "EnvironmentSatisfaction": EnvironmentSatisfaction,
            "Gender": Gender,
            "HourlyRate": HourlyRate,
            "JobInvolvement": JobInvolvement,
            "JobLevel": JobLevel,
            "JobRole": JobRole,
            "JobSatisfaction": JobSatisfaction,
            "MaritalStatus": MaritalStatus,
            "MonthlyIncome": MonthlyIncome,
            "MonthlyRate": MonthlyRate,
            "NumCompaniesWorked": NumCompaniesWorked,
            "OverTime": OverTime,
            "PercentSalaryHike": PercentSalaryHike,
            "PerformanceRating": PerformanceRating,
            "RelationshipSatisfaction": RelationshipSatisfaction,
            "StockOptionLevel": StockOptionLevel,
            "TotalWorkingYears": TotalWorkingYears,
            "TrainingTimesLastYear": TrainingTimesLastYear,
            "WorkLifeBalance": WorkLifeBalance,
            "YearsAtCompany": YearsAtCompany,
            "YearsInCurrentRole": YearsInCurrentRole,
            "YearsSinceLastPromotion": YearsSinceLastPromotion,
            "YearsWithCurrManager": YearsWithCurrManager
        }
        
        # Create DataFrame
        df_input = pd.DataFrame([input_data])
        
        # Encode categorical columns
        cat_cols = df_input.select_dtypes(include="object").columns
        for col in cat_cols:
            if col in label_encoders:
                le = label_encoders[col]
                if df_input[col].values[0] in le.classes_:
                    df_input[col] = le.transform(df_input[col])
                else:
                    df_input[col] = 0
            else:
                df_input[col] = 0
        
        # Scale numeric columns
        num_cols = df_input.select_dtypes(include=[np.number]).columns.tolist()
        df_input[num_cols] = scaler.transform(df_input[num_cols])
        
        # Make prediction
        prob = model.predict_proba(df_input[features])[0][1]
        pred = model.predict(df_input[features])[0]
        
        # Display results with three risk levels
        st.markdown("---")
        st.markdown("## 📊 Prediction Results")
        
        if prob >= 0.6:  # High risk threshold
            st.markdown(f"""
            <div class='risk-high'>
                <h2 style='color: #d32f2f; margin-top: 0;'>🔴 HIGH ATTRITION RISK</h2>
                <h1 style='color: #d32f2f; font-size: 3em; margin: 0.5rem 0;'>{prob*100:.1f}%</h1>
                <p style='font-size: 1.2em; margin: 0;'>This employee is likely to leave the company.</p>
            </div>
            """, unsafe_allow_html=True)
        elif prob >= 0.35:  # Medium risk threshold
            st.markdown(f"""
            <div class='risk-medium'>
                <h2 style='color: #f57c00; margin-top: 0;'>🟡 MEDIUM ATTRITION RISK</h2>
                <h1 style='color: #f57c00; font-size: 3em; margin: 0.5rem 0;'>{prob*100:.1f}%</h1>
                <p style='font-size: 1.2em; margin: 0;'>This employee shows some risk factors. Monitor closely.</p>
            </div>
            """, unsafe_allow_html=True)
        else:  # Low risk
            st.markdown(f"""
            <div class='risk-low'>
                <h2 style='color: #388e3c; margin-top: 0;'>🟢 LOW ATTRITION RISK</h2>
                <h1 style='color: #388e3c; font-size: 3em; margin: 0.5rem 0;'>{(1-prob)*100:.1f}%</h1>
                <p style='font-size: 1.2em; margin: 0;'>This employee is likely to stay with the company.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Risk factors analysis
        st.markdown("---")
        st.markdown("### 🎯 Risk Factor Analysis")
        
        risk_factors = []
        protective_factors = []
        
        # Satisfaction factors (MOST IMPORTANT)
        if JobSatisfaction <= 2:
            risk_factors.append("😟 Low job satisfaction (Critical Factor)")
        elif JobSatisfaction >= 3:
            protective_factors.append("😊 Good job satisfaction")
        
        if EnvironmentSatisfaction <= 2:
            risk_factors.append("🏢 Poor work environment (Critical Factor)")
        elif EnvironmentSatisfaction >= 3:
            protective_factors.append("🏢 Positive work environment")
        
        if WorkLifeBalance <= 2:
            risk_factors.append("⚖️ Poor work-life balance (Critical Factor)")
        elif WorkLifeBalance >= 3:
            protective_factors.append("⚖️ Good work-life balance")
        
        if RelationshipSatisfaction <= 2:
            risk_factors.append("👥 Poor workplace relationships")
        elif RelationshipSatisfaction >= 3:
            protective_factors.append("👥 Good workplace relationships")
        
        # Overtime and involvement
        if OverTime == "Yes":
            risk_factors.append("⏰ Frequent overtime work")
        else:
            protective_factors.append("⏰ No overtime required")
        
        if JobInvolvement <= 2:
            risk_factors.append("🎯 Low job involvement")
        elif JobInvolvement >= 3:
            protective_factors.append("🎯 High job involvement")
        
        # Compensation
        if MonthlyIncome < 3500:
            risk_factors.append("💰 Below-average salary")
        elif MonthlyIncome >= 7000:
            protective_factors.append("💰 Competitive salary")
        
        if StockOptionLevel == 0:
            risk_factors.append("📊 No stock options")
        elif StockOptionLevel >= 2:
            protective_factors.append("📊 Good stock options")
        
        # Career progression
        if YearsSinceLastPromotion >= 5:
            risk_factors.append("📈 No recent promotion (5+ years)")
        elif YearsSinceLastPromotion <= 2:
            protective_factors.append("📈 Recent promotion")
        
        # Tenure
        if YearsAtCompany < 2:
            risk_factors.append("🆕 New employee (< 2 years)")
        elif YearsAtCompany >= 7:
            protective_factors.append("🏆 Long company tenure")
        
        # Demographics
        if Age < 28:
            risk_factors.append("👶 Young employee (higher mobility)")
        elif Age >= 40:
            protective_factors.append("👴 Mature employee (more stable)")
        
        # Job hopping
        if NumCompaniesWorked >= 5:
            risk_factors.append("🔄 Frequent job changes (5+ companies)")
        elif NumCompaniesWorked <= 2:
            protective_factors.append("🔄 Stable work history")
        
        # Commute
        if DistanceFromHome >= 20:
            risk_factors.append("🚗 Long commute (20+ km)")
        elif DistanceFromHome <= 10:
            protective_factors.append("🚗 Short commute")
        
        # Training
        if TrainingTimesLastYear == 0:
            risk_factors.append("📚 No training last year")
        elif TrainingTimesLastYear >= 3:
            protective_factors.append("📚 Good training opportunities")
        
        # Display factors
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### ⚠️ Risk Factors")
            if risk_factors:
                for factor in risk_factors:
                    st.markdown(f"<div class='metric-card' style='color: #d32f2f;'>{factor}</div>", 
                              unsafe_allow_html=True)
            else:
                st.success("No significant risk factors detected")
        
        with col2:
            st.markdown("#### ✅ Protective Factors")
            if protective_factors:
                for factor in protective_factors:
                    st.markdown(f"<div class='metric-card' style='color: #388e3c;'>{factor}</div>", 
                              unsafe_allow_html=True)
            else:
                st.warning("No significant protective factors detected")
        
        # Recommendations based on probability
        st.markdown("---")
        if prob >= 0.6:
            st.markdown("### 💡 Urgent Action Required")
            st.error("""
            **Immediate Interventions Needed:**
            
            1. 🚨 **Schedule urgent meeting** - Discuss concerns within 48 hours
            2. 💰 **Compensation review** - Evaluate salary and benefits immediately
            3. 📈 **Career development plan** - Create clear advancement path
            4. ⚖️ **Workload assessment** - Review overtime and work-life balance
            5. 🎯 **Mentorship program** - Assign senior mentor
            6. 🎓 **Training investment** - Provide immediate learning opportunities
            7. 🏆 **Recognition initiative** - Acknowledge contributions publicly
            8. 🔄 **Role assessment** - Consider lateral moves or special projects
            """)
        elif prob >= 0.35:
            st.markdown("### 💡 Preventive Actions Recommended")
            st.warning("""
            **Proactive Measures:**
            
            1. 📅 **Regular check-ins** - Schedule monthly one-on-ones
            2. 💬 **Feedback sessions** - Understand concerns and goals
            3. 🎯 **Goal alignment** - Ensure clear objectives and expectations
            4. 📚 **Development opportunities** - Offer training and workshops
            5. 👥 **Team engagement** - Foster positive team dynamics
            6. 🏅 **Recognition** - Regularly acknowledge good work
            """)
        else:
            st.markdown("### 💡 Retention Best Practices")
            st.success("""
            **Continue Success Strategies:**
            
            1. ✅ **Maintain engagement** - Keep communication channels open
            2. 🎯 **Clear objectives** - Ensure alignment with company goals
            3. 🏆 **Regular recognition** - Acknowledge contributions
            4. 📚 **Growth opportunities** - Support continuous learning
            5. 💪 **Team building** - Maintain positive work culture
            6. 🔄 **Career planning** - Discuss long-term goals annually
            """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🤖 Powered by Machine Learning (Random Forest with SMOTE) | Built with Streamlit</p>
    <p style='font-size: 0.8em;'>Model trained on IBM HR Analytics Employee Attrition dataset</p>
    <p style='font-size: 0.8em;'>⚠️ Predictions are probabilistic and should be used as guidance alongside human judgment</p>
</div>
""", unsafe_allow_html=True)