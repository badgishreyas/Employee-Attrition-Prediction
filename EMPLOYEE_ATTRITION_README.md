# 💼 AI-Powered Employee Attrition Predictor

Predict employee turnover risk and enable proactive retention strategies

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](#)

## 🎯 Overview

This project implements an AI-driven HR analytics system for predicting employee attrition risk using machine learning. The system analyzes 29 employee attributes including satisfaction levels, compensation, career progression, and work-life balance to identify at-risk employees before they leave, enabling HR teams to implement targeted retention strategies.

## ✨ Key Features

- **Three-Tier Risk Assessment**: Low (Green), Medium (Yellow), High (Red) risk categorization
- **Real-Time Predictions**: Instant attrition probability calculation
- **Comprehensive Risk Analysis**:
  - Identifies specific risk factors (satisfaction, compensation, workload)
  - Highlights protective factors (tenure, engagement, benefits)
- **Actionable Recommendations**: Customized intervention strategies based on risk level
- **Interactive Dashboard**: User-friendly form with 29 employee attributes
- **Professional UI**: Color-coded results with gradient backgrounds and smooth transitions
- **Model Performance Tracking**: Random Forest with SMOTE for handling class imbalance

## 🚀 Demo

- **Live Application**: [https://employee-attrition-prediction-sys.streamlit.app/<img width="468" height="27" alt="image" src="https://github.com/user-attachments/assets/8887b13d-6424-47af-aef3-f86eb74b230f" />]
- **Video Demo**: [Employee Attrition.mp4<img width="468" height="50" alt="image" src="https://github.com/user-attachments/assets/b9523e7c-6c2f-4b14-a160-b7d7f91fbf55" />]

## 📊 Dataset

**Source**: IBM HR Analytics Employee Attrition Dataset

**Features** (29 attributes):

### Personal Information
- Age
- Gender
- Marital Status
- Education Level (1-5)
- Education Field
- Distance From Home

### Job Details
- Department
- Job Role
- Job Level (1-5)
- Business Travel Frequency
- Overtime Status

### Compensation
- Monthly Income
- Hourly Rate
- Daily Rate
- Monthly Rate
- Stock Option Level (0-3)
- Percent Salary Hike

### Satisfaction Metrics (1-4 scale)
- Job Satisfaction
- Environment Satisfaction
- Relationship Satisfaction
- Work-Life Balance
- Job Involvement
- Performance Rating

### Career Progression
- Total Working Years
- Years At Company
- Years In Current Role
- Years Since Last Promotion
- Years With Current Manager
- Number of Companies Worked
- Training Times Last Year

**Target**: Binary classification (Stay = 0, Leave = 1)

## 🛠️ Technology Stack

- **Frontend**: Streamlit with custom CSS
- **ML Framework**: Scikit-learn (Random Forest Classifier)
- **Data Balancing**: SMOTE (Synthetic Minority Over-sampling Technique)
- **Data Processing**: Pandas, NumPy
- **Model Serialization**: Pickle
- **Deployment**: Streamlit Cloud

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/[username]/employee-attrition-predictor.git
cd employee-attrition-predictor

# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run app.py
```

## 💻 Usage

### Step 1: Enter Employee Information

Fill out the comprehensive form with 29 attributes across four categories:

1. **Personal & Job Information**
   - Basic demographics
   - Job details
   - Career history

2. **Satisfaction & Work-Life Balance**
   - Job satisfaction (1-4)
   - Environment satisfaction (1-4)
   - Relationship satisfaction (1-4)
   - Work-life balance (1-4)

3. **Work Details**
   - Travel requirements
   - Overtime status
   - Career progression metrics

4. **Additional Information**
   - Education background
   - Compensation details
   - Stock options

### Step 2: Get Risk Assessment

Click **"🔍 Predict Attrition Risk"** to receive:

1. **Risk Level Classification**:
   - 🔴 **High Risk** (≥60% probability)
   - 🟡 **Medium Risk** (35-59% probability)
   - 🟢 **Low Risk** (<35% probability)

2. **Detailed Probability Score**

3. **Risk Factor Analysis**:
   - ⚠️ Identified risk factors
   - ✅ Protective factors

4. **Personalized Recommendations**:
   - Urgent actions (High Risk)
   - Preventive measures (Medium Risk)
   - Best practices (Low Risk)

## 🎯 Risk Assessment Framework

### High Risk (≥60% Probability) 🔴

**Indicators**:
- Very low satisfaction scores (<2)
- No recent promotions (5+ years)
- Excessive overtime
- Below-market compensation
- Poor work-life balance

**Actions**:
- ✅ Urgent meeting within 48 hours
- ✅ Immediate compensation review
- ✅ Career development plan
- ✅ Workload assessment
- ✅ Mentorship assignment
- ✅ Training investment
- ✅ Public recognition
- ✅ Role assessment

### Medium Risk (35-59% Probability) 🟡

**Indicators**:
- Mixed satisfaction scores
- Moderate career stagnation
- Some concerning factors
- Average compensation

**Actions**:
- ✅ Monthly one-on-one check-ins
- ✅ Regular feedback sessions
- ✅ Goal alignment meetings
- ✅ Development opportunities
- ✅ Team engagement initiatives
- ✅ Regular recognition

### Low Risk (<35% Probability) 🟢

**Indicators**:
- High satisfaction across metrics
- Recent promotions
- Competitive compensation
- Good work-life balance
- Long tenure

**Actions**:
- ✅ Maintain engagement
- ✅ Clear objectives
- ✅ Regular recognition
- ✅ Growth opportunities
- ✅ Team building
- ✅ Annual career planning

## 📈 Model Performance

### Algorithm: Random Forest Classifier

**Preprocessing**:
- Label Encoding for categorical variables
- Standard Scaling for numerical features
- SMOTE for handling class imbalance

**Key Metrics**:
- Accuracy: [Insert value]
- Precision: [Insert value]
- Recall: [Insert value]
- F1-Score: [Insert value]
- ROC-AUC: [Insert value]

### Feature Importance (Top 10)

1. 🏆 Job Satisfaction
2. 💰 Monthly Income
3. ⏰ Overtime
4. ⚖️ Work-Life Balance
5. 🏢 Environment Satisfaction
6. 📈 Years Since Last Promotion
7. 🎯 Job Involvement
8. 👥 Relationship Satisfaction
9. 📊 Stock Option Level
10. 🆕 Years At Company

## 🗂️ Project Structure

```
employee-attrition-predictor/
├── app.py                              # Main Streamlit application
├── requirements.txt                    # Python dependencies
├── WA_Fn-UseC_-HR-Employee-Attrition.csv  # Original dataset
├── model.pkl                           # Trained Random Forest model
├── scaler.pkl                          # Feature scaler
├── label_encoders.pkl                  # Category encoders
├── features_list.pkl                   # Feature order
├── target_encoder.pkl                  # Target encoder
├── master.ipynb                        # Model training notebook
└── background.jpg                      # UI background (optional)
```

## 🎨 Risk Factors Analyzed

### Critical Factors (Highest Impact)

#### Satisfaction Metrics
- **Job Satisfaction**: Direct predictor of retention
- **Environment Satisfaction**: Workplace culture impact
- **Work-Life Balance**: Burnout prevention
- **Relationship Satisfaction**: Team dynamics

#### Compensation
- **Monthly Income**: Competitive pay
- **Stock Options**: Long-term incentives
- **Salary Hike**: Recognition of value

#### Career Progression
- **Years Since Promotion**: Career stagnation
- **Training Opportunities**: Development investment
- **Job Level**: Career advancement

### Secondary Factors

#### Work Conditions
- **Overtime**: Work intensity
- **Business Travel**: Work-life disruption
- **Distance From Home**: Commute burden

#### Demographics
- **Age**: Life stage considerations
- **Tenure**: Organizational commitment
- **Job Hopping History**: Stability patterns

#### Engagement
- **Job Involvement**: Work engagement
- **Performance Rating**: Recognition

## 💡 Retention Strategies by Factor

### For Low Satisfaction
- 📊 **Conduct surveys** to understand specific concerns
- 🎯 **Set clear expectations** and achievable goals
- 👥 **Improve manager-employee relationships**
- 🏆 **Implement recognition programs**

### For Compensation Issues
- 💰 **Market salary benchmarking**
- 📈 **Performance-based bonuses**
- 📊 **Stock option programs**
- 🎁 **Enhanced benefits packages**

### For Career Stagnation
- 📚 **Professional development programs**
- 🎓 **Tuition reimbursement**
- 🔄 **Lateral move opportunities**
- 👔 **Leadership training**

### For Work-Life Balance
- ⏰ **Flexible working hours**
- 🏠 **Remote work options**
- 🚫 **Overtime reduction**
- 🏖️ **Generous PTO policies**

### For Poor Engagement
- 🎯 **Meaningful project assignments**
- 🤝 **Team building activities**
- 💬 **Open communication channels**
- 🏅 **Employee recognition events**

## 📊 Probability Interpretation

| Probability Range | Risk Level | Interpretation | Action Priority |
|------------------|------------|----------------|----------------|
| 0-20% | Very Low | Highly engaged | Maintain |
| 21-34% | Low | Stable | Monitor |
| 35-49% | Medium | Some concerns | Proactive |
| 50-59% | Medium-High | Multiple red flags | Immediate |
| 60-74% | High | Likely to leave | Urgent |
| 75-100% | Very High | Critical risk | Emergency |

## 🔬 Model Training Details

Located in `master.ipynb`:

### 1. Data Preprocessing
```python
# Handle missing values
# Encode categorical variables
# Scale numerical features
# Split train-test (80-20)
```

### 2. Class Imbalance Handling
```python
# SMOTE (Synthetic Minority Over-sampling Technique)
# Balances Stay vs. Leave classes
```

### 3. Model Training
```python
# Random Forest Classifier
# Hyperparameter tuning
# Cross-validation
```

### 4. Model Evaluation
```python
# Classification metrics
# Confusion matrix
# ROC curve analysis
# Feature importance
```

## 🎯 Business Impact

### Cost Savings
- **Recruitment Costs**: Avoid $30,000-50,000 per replacement
- **Training Costs**: Preserve onboarding investments
- **Productivity**: Maintain institutional knowledge

### Retention Improvement
- **Early Intervention**: Identify risks 3-6 months before departure
- **Targeted Strategies**: Focus resources on high-risk employees
- **Proactive Culture**: Shift from reactive to preventive HR

### Employee Satisfaction
- **Personalized Attention**: Demonstrate company cares
- **Career Development**: Invest in growth opportunities
- **Work Environment**: Continuous improvement based on data

## 🔮 Future Enhancements

- [ ] **Sentiment Analysis**: Analyze exit interview text
- [ ] **Time Series Modeling**: Predict optimal intervention timing
- [ ] **Recommendation Engine**: AI-suggested retention strategies
- [ ] **Dashboard Analytics**: Executive summary visualizations
- [ ] **Integration**: Connect with HRIS systems
- [ ] **A/B Testing**: Measure intervention effectiveness
- [ ] **Predictive Alerts**: Automated notifications for HR
- [ ] **Mobile App**: Manager access on-the-go
- [ ] **Historical Tracking**: Employee risk score over time
- [ ] **Team Risk Assessment**: Department-level analysis

## 👥 Author

**[Your Friend's Name]**
- Programme: MSc Big Data & AI
- Module: M516 Business Project in Big Data & AI
- Institution: Gisma University of Applied Sciences

## 📄 License

This project is developed for academic purposes as part of MSc Big Data & AI program.

## 🙏 Acknowledgments

- IBM HR Analytics Dataset
- Streamlit framework
- Scikit-learn library
- SMOTE-ENN for class balancing
- HR Analytics best practices

## ⚠️ Important Note

**Predictions are probabilistic and should be used as guidance alongside human judgment.**

This tool is designed to:
- ✅ Support HR decision-making
- ✅ Identify patterns in employee data
- ✅ Enable proactive interventions

This tool should NOT:
- ❌ Be the sole basis for HR decisions
- ❌ Replace human judgment and empathy
- ❌ Be used for discriminatory practices

---

<p align="center">
  <b>🤖 Powered by Machine Learning</b>
  <br>
  <i>Building better workplaces through data-driven insights</i>
</p>
