"""Shared definitions for Phases 5–8."""
import numpy as np, pandas as pd
Y = "Productivity_Change_Percent"
ORD = {
 "AI_Agent_Usage": ["No Usage","Low","Moderate","High","Very High"],
 "AI_Skill_Level": ["Beginner","Intermediate","Advanced","Expert"],
 "Human_AI_Collaboration": ["Low","Moderate","High","Excellent"],
 "Overall_AI_Impact": ["Negative","Neutral","Positive","Highly Positive"],
 "Workload_Level": ["Low","Moderate","High","Very High"],
 "Company_Size": ["Small (1-50)","Medium (51-250)","Large (251-1000)","Enterprise (1000+)"],
 "Age_Group": ["18-24","25-34","35-44","45-54","55+"],
}
# Model A = antecedents only (no outcome-proximate variables)
NUM_A = ["AI_Agent_Usage_ord","AI_Skill_Level_ord","Human_AI_Collaboration_ord","Trust_in_AI","Training_Hours",
         "Monthly_AI_Cost","Company_Size_ord","Age_Group_ord","Workload_Level_ord","Year"]
CAT_A = ["AI_Agent_Type","Industry","Job_Role","Region"]
# Model B adds mechanism (outcome-proximate) variables – decomposition only
NUM_B = NUM_A + ["Tasks_Automated","Hours_Saved_Per_Week","Error_Rate","Job_Satisfaction"]
NICE = {"AI_Agent_Usage_ord":"AI agent usage","AI_Skill_Level_ord":"AI skill level","Human_AI_Collaboration_ord":"Human–AI collaboration",
        "Trust_in_AI":"Trust in AI","Training_Hours":"Training hours","Monthly_AI_Cost":"Monthly AI cost",
        "Company_Size_ord":"Company size","Age_Group_ord":"Age group","Workload_Level_ord":"Workload","Year":"Year (control)",
        "Tasks_Automated":"Tasks automated","Hours_Saved_Per_Week":"Hours saved/week","Error_Rate":"Error rate","Job_Satisfaction":"Job satisfaction"}
def load(path):
    df = pd.read_csv(path)
    return df[df[Y].notna()].reset_index(drop=True)
