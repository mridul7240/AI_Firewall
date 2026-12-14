from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import streamlit as st
import torch
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, roc_auc_score,
                             precision_recall_curve, average_precision_score,
                             precision_recall_fscore_support)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import load_preprocessor, transform_data  # pyright: ignore[reportMissingImports]
from gnn import TrafficGNN, train_gnn, predict_gnn, binary_metrics  # pyright: ignore[reportMissingImports]
st.markdown("<style>.main{background:#f5f7fb}.block-container{padding-top:1.8rem;max-width:1500px}[data-testid='stMetric']{background:#e8eef6;border:1px solid #cbd5e1;padding:16px 18px;border-radius:12px;box-shadow:0 2px 8px rgba(15,35,60,.06)}[data-testid='stMetricLabel']{color:#425466!important;font-weight:600}[data-testid='stMetricValue']{color:#16324f!important;font-weight:700}[data-testid='stMetricDelta']{color:#526477!important}.hero{padding:26px 30px;border-radius:16px;background:linear-gradient(120deg,#10233f,#176b87);color:white;margin-bottom:18px}.hero h1{margin:0;color:white}.hero p{margin:8px 0 0;color:#d9edf5}</style>", unsafe_allow_html=True)
DATA_DIR, MODEL_DIR = ROOT / "data", ROOT / "models"
TEST_PATH = DATA_DIR / "UNSW_NB15_testing-set.csv"
@st.cache_data(show_spinner=False)
def load_builtin():
    return pd.read_csv(TEST_PATH)
@st.cache_resource(show_spinner="Loading trained graph models…")
def get_gnn():
    saved = [MODEL_DIR / "gnn_binary.pt", MODEL_DIR / "gnn_binary_scaler.pkl", MODEL_DIR / "gnn_attack_cat.pt", MODEL_DIR / "gnn_attack_cat_scaler.pkl", MODEL_DIR / "gnn_attack_cat_meta.pkl"]
    if any(path.exists() for path in saved) and not all(path.exists() for path in saved):
        for path in saved:
            path.unlink(missing_ok=True)
    if all(path.exists() for path in saved):
        meta = joblib.load(saved[4])
        binary = TrafficGNN(meta["binary_input_dim"], 2)
        binary.load_state_dict(torch.load(saved[0], map_location="cpu", weights_only=True))
        classifier = TrafficGNN(meta["category_input_dim"], len(meta["classes"]))
        classifier.load_state_dict(torch.load(saved[2], map_location="cpu", weights_only=True))
        return binary, joblib.load(saved[1]), classifier, joblib.load(saved[3]), {"encoder": meta["encoder"], "classes": meta["classes"]}
    torch.manual_seed(7)
    train_df = pd.read_csv(DATA_DIR / "UNSW_NB15_training-set.csv")
    binary, binary_scaler, _ = train_gnn(train_df, epochs=10, task="binary")
    classifier, classifier_scaler, classifier_meta = train_gnn(train_df, epochs=10, task="attack_cat")
    torch.save(binary.state_dict(), saved[0])
    joblib.dump(binary_scaler, saved[1])
    torch.save(classifier.state_dict(), saved[2])
    joblib.dump(classifier_scaler, saved[3])
    joblib.dump({"encoder": classifier_meta["encoder"], "classes": classifier_meta["classes"], "binary_input_dim": binary.input_dim, "category_input_dim": classifier.input_dim}, saved[4])
    return binary, binary_scaler, classifier, classifier_scaler, classifier_meta
def validate_upload(frame):
    required = ["dur", "proto", "state", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl", "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt"]
    if frame.empty:
        raise ValueError("Dataset is empty.")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("Required features missing: " + ", ".join(missing))
    return frame

def dqn_predict(df):
    if not (MODEL_DIR / "dqn_firewall.zip").exists() or not (MODEL_DIR / "preprocessor.pkl").exists():
        return None, "DQN artifact or saved preprocessor is missing. Train the existing DQN first."
    try:
        from stable_baselines3 import DQN
        features = transform_data(df, load_preprocessor(str(MODEL_DIR / "preprocessor.pkl")))
        model = DQN.load(str(MODEL_DIR / "dqn_firewall"))
        return np.asarray([int(model.predict(row, deterministic=True)[0]) for row in features]), None
    except Exception as exc:
        return None, f"Could not load/run DQN: {exc}"
def plot_confusion(cm, title):
    labels = ["ALLOW / Normal", "BLOCK / Attack"]
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, colorscale="Blues", showscale=True,
        text=cm, texttemplate="%{text}", hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Records: %{z}<extra></extra>"
    ))
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="Actual", height=360, margin=dict(l=10,r=10,t=55,b=20))
    return fig
st.markdown("<div class='hero'><h1>🛡️ AI Firewall Traffic Intelligence</h1><p>Dataset-based prototype · DQN firewall actions · graph-based attack detection · UNSW-NB15</p></div>", unsafe_allow_html=True)
with st.sidebar:
    st.title("Navigation")
    page = st.radio("Dashboard", ["Home", "Traffic analysis", "Evaluation & analytics", "About models"])
    st.divider()
    st.caption("Dataset analysis only. This prototype does not monitor live traffic or filter packets.")
    st.caption("Graph input is capped at 12,000 records per scoring run.")
if "analysis" not in st.session_state: st.session_state.analysis = None
if page == "Home":
    st.subheader("Security decisions with contextual traffic intelligence")
    st.write("Explore UNSW-NB15 records, compare the existing DQN action policy with a graph neural network, inspect attack categories, and export results.")
    c1,c2,c3=st.columns(3); c1.metric("Decision model","DQN","ALLOW / BLOCK actions"); c2.metric("Context model","GNN","Normal / attack patterns"); c3.metric("Attack labels","UNSW-NB15","attack_cat classifier")
    st.info("Start in **Traffic analysis** to choose records and run models. GNN and attack-category models train only on the separate training split.")
    if TEST_PATH.exists():
        data=load_builtin(); a,b=st.columns(2); a.metric("Testing records",f"{len(data):,}"); b.metric("Ground-truth labels","Available" if "label" in data else "Unavailable"); st.dataframe(data.head(8),use_container_width=True,hide_index=True)
elif page == "Traffic analysis":
    st.subheader("Inspect and score traffic")
    source=st.radio("Dataset source",["Existing UNSW-NB15 testing split","Upload compatible CSV"],horizontal=True)
    if source.startswith("Existing"):
        if not TEST_PATH.exists(): st.error(f"Missing dataset: {TEST_PATH}"); st.stop()
        data=load_builtin()
    else:
        upload=st.file_uploader("Upload CSV with UNSW-NB15-compatible traffic features",type=["csv"])
        if upload is None: st.info("Upload a CSV to preview records and run analysis."); st.stop()
        try:
            data=pd.read_csv(upload)
            validate_upload(data)
        except Exception as exc: st.error(f"Could not read compatible CSV: {exc}"); st.stop()
    if data.empty: st.warning("Dataset is empty."); st.stop()
    st.caption(f"Loaded {len(data):,} records and {len(data.columns)} columns."); st.dataframe(data.head(12),use_container_width=True,hide_index=True)
    required=["dur","proto","state","spkts","dpkts","sbytes","dbytes","rate","sttl","dttl","sload","dload","sloss","dloss","sinpkt","dinpkt"]
    missing=[col for col in required if col not in data]
    if missing: st.error("Required features missing: "+", ".join(missing)); st.stop()
    row_limit=len(data)
    count=st.slider("Records to analyze (first N rows)",min_value=1,max_value=row_limit,value=min(1000,row_limit),step=max(1,min(1000,row_limit//100 or 1)),help=f"Choose any number of rows from 1 to {row_limit:,}. Larger runs may take longer; graph scoring is capped at 12,000 records.")
    live_mode=st.checkbox("Simulated live mode (stream this dataset in batches)")
    if live_mode:
        batch_size=st.number_input("Rows per simulated batch",min_value=1,max_value=min(12000,row_limit),value=min(500,row_limit),step=1)
        interval=st.slider("Seconds between batches",0.2,5.0,1.0,0.2)
        if st.button("Start simulated stream",type="primary"):
            progress=st.progress(0); stream_area=st.empty()
            for end in range(min(int(batch_size),count),count+int(batch_size),int(batch_size)):
                stop=min(end,count); stream_area.dataframe(data.iloc[:stop].tail(int(batch_size)),use_container_width=True,hide_index=True)
                progress.progress(min(stop/count,1.0)); time.sleep(interval)
            st.success(f"Simulated stream completed: {count:,} dataset records shown in batches.")
    selected=data.iloc[:count].copy().reset_index(drop=True)
    models=st.multiselect("Models",["DQN firewall action","GNN attack detection","Attack-category classifier"],default=["DQN firewall action","GNN attack detection","Attack-category classifier"])
    if st.button("Analyze selected records",type="primary",use_container_width=True):
        result=selected.copy(); result["actual_label"]=pd.to_numeric(result["label"],errors="coerce") if "label" in result else np.nan; result["actual_decision"]=result["actual_label"].map({0:"ALLOW",1:"BLOCK"})
        dqn=None; dmetrics=None; gpred=None; gmetrics=None; gprob=None; category_metrics=None
        if "DQN firewall action" in models:
            with st.spinner("Running saved DQN policy…"): dqn,error=dqn_predict(selected)
            if error: st.warning(error)
            if dqn is not None:
                result["dqn_action"]=np.where(dqn==1,"BLOCK","ALLOW")
                if "label" in result: result["dqn_correct"]=dqn==pd.to_numeric(result["label"],errors="coerce").fillna(-1).to_numpy()
        if "GNN attack detection" in models or "Attack-category classifier" in models:
            try:
                binary,scaler,classifier,catscaler,catmeta=get_gnn()
                if "GNN attack detection" in models:
                    idx,probs=predict_gnn(binary,selected,scaler); gprob=np.full(len(selected),np.nan); gprob[idx]=probs[:,1] if probs.shape[1]>1 else 0
                    gpred=np.zeros(len(selected),dtype=int); gpred[idx]=(gprob[idx]>=0.5).astype(int)
                    result["gnn_detection"]=np.where(gpred==1,"Attack","Normal"); result["gnn_attack_probability"]=gprob
                    if "label" in selected:
                        y_eval=pd.to_numeric(selected["label"],errors="coerce").to_numpy(); valid_eval=np.isfinite(y_eval)&np.isin(y_eval,[0,1])&np.isfinite(gprob)
                        if valid_eval.any(): gmetrics=binary_metrics(y_eval[valid_eval].astype(int),gpred[valid_eval])
                if "Attack-category classifier" in models:
                    cidx,cprobs=predict_gnn(classifier,selected,catscaler); catpred=np.array(["Not scored"]*len(selected),dtype=object); catpred[cidx]=np.asarray(catmeta["encoder"].classes_)[cprobs.argmax(axis=1)]; result["predicted_attack_cat"]=catpred
            except Exception as exc: st.error(f"GNN analysis failed: {exc}")
        if dqn is not None and "label" in selected:
            y_eval=pd.to_numeric(selected["label"],errors="coerce").to_numpy(); valid_eval=np.isfinite(y_eval)&np.isin(y_eval,[0,1])
            if valid_eval.any(): dmetrics=binary_metrics(y_eval[valid_eval].astype(int),dqn[valid_eval])
        if "label" in selected:
            actual=pd.to_numeric(selected["label"],errors="coerce").fillna(-1).astype(int)
            valid_actual=actual.isin([0,1]).to_numpy()
            if dqn is not None: result["dqn_correct"]=np.where(valid_actual,dqn==actual.to_numpy(),np.nan)
            if gpred is not None: result["gnn_correct"]=np.where(valid_actual & np.isfinite(gprob),gpred==actual.to_numpy(),np.nan)
        if "attack_cat" in selected and "predicted_attack_cat" in result:
            actual_categories=selected["attack_cat"].fillna("Unknown").astype(str).to_numpy()
            result["attack_cat_correct"]=np.where(result["predicted_attack_cat"]=="Not scored",np.nan,result["predicted_attack_cat"].to_numpy()==actual_categories)
            category_scored=result["predicted_attack_cat"]!="Not scored"
            if category_scored.any():
                y_true=actual_categories[category_scored.to_numpy()]
                y_pred=result.loc[category_scored,"predicted_attack_cat"].to_numpy()
                category_names=sorted(set(y_true)|set(y_pred))
                precision,recall,f1,support=precision_recall_fscore_support(y_true,y_pred,labels=category_names,zero_division=0)
                category_metrics=pd.DataFrame({"Attack category":category_names,"Precision":precision,"Recall":recall,"F1":f1,"Support":support})
        actual_for_curves=pd.to_numeric(selected["label"],errors="coerce").to_numpy() if "label" in selected else None
        dqn_scores=dqn.astype(float) if dqn is not None else None
        st.session_state.analysis={"result":result,"dqn":dqn,"gnn":gpred,"dqn_scores":dqn_scores,"gnn_scores":gprob,"dqn_metrics":dmetrics,"gnn_metrics":gmetrics,"actual":actual_for_curves,"attack_category_metrics":category_metrics}; st.success("Analysis complete. Open Evaluation & analytics for metrics and charts.")
    if st.session_state.analysis:
        result=st.session_state.analysis["result"]
        st.markdown("#### Prediction results")
        if "proto" in result:
            proto_options=sorted(result["proto"].fillna("Unknown").astype(str).unique())
            selected_protocols=st.multiselect("Filter by protocol",proto_options,default=proto_options)
            result=result[result["proto"].fillna("Unknown").astype(str).isin(selected_protocols)]
        if "attack_cat" in result:
            category_options=sorted(result["attack_cat"].fillna("Unknown").astype(str).unique())
            selected_categories=st.multiselect("Filter by actual attack category",category_options,default=category_options)
            result=result[result["attack_cat"].fillna("Unknown").astype(str).isin(selected_categories)]
        if "gnn_attack_probability" in result:
            valid_scores=result["gnn_attack_probability"].dropna()
            if not valid_scores.empty:
                score_range=st.slider("GNN attack probability filter",0.0,1.0,(0.0,1.0),0.01)
                result=result[result["gnn_attack_probability"].between(*score_range)|result["gnn_attack_probability"].isna()]
        st.dataframe(result,use_container_width=True,hide_index=True)
        if not result.empty:
            row_idx=st.selectbox("Inspect a record",result.index.tolist(),format_func=lambda i:f"Dataset row {i+1}")
            record=result.loc[row_idx]
            left_record,right_record=st.columns(2)
            left_record.json(record.drop(labels=["dqn_action","gnn_detection","gnn_attack_probability"],errors="ignore").to_dict())
            right_record.metric("GNN attack probability",f"{record.get('gnn_attack_probability',float('nan')):.3f}" if pd.notna(record.get('gnn_attack_probability',np.nan)) else "Unavailable")
            right_record.metric("DQN action",str(record.get("dqn_action","Unavailable")))
            right_record.metric("GNN decision",str(record.get("gnn_detection","Unavailable")))
            if pd.notna(record.get("gnn_attack_probability",np.nan)):
                st.caption("GNN feature explanations are shown as perturbation-based sensitivity estimates (not SHAP values or attention weights).")
                try:
                    with st.spinner("Estimating local feature sensitivity…"):
                        feature_cols=[c for c in ["dur","spkts","dpkts","sbytes","dbytes","rate","sttl","dttl","sload","dload","sloss","dloss","sinpkt","dinpkt"] if c in result]
                        if feature_cols and st.session_state.analysis.get("gnn_scores") is not None:
                            gnn_model,gnn_scaler,*_=get_gnn()
                            deltas=[]
                            for col in feature_cols:
                                altered=result.loc[[row_idx]].copy(); altered[col]=pd.to_numeric(altered[col],errors="coerce").fillna(0).median()
                                ids, altered_probs=predict_gnn(gnn_model,altered,gnn_scaler)
                                deltas.append(abs(float(record["gnn_attack_probability"])-float(altered_probs[0,1])) if len(ids) else 0.0)
                            importance=pd.DataFrame({"Feature":feature_cols,"Local sensitivity":deltas}).sort_values("Local sensitivity",ascending=False).head(10)
                            st.plotly_chart(px.bar(importance,x="Local sensitivity",y="Feature",orientation="h",title="Local GNN feature sensitivity"),use_container_width=True)
                except Exception as exc: st.caption(f"Local explanation unavailable: {exc}")
        st.download_button("Download prediction report (CSV)",result.to_csv(index=False).encode("utf-8"),file_name="ai_firewall_predictions.csv",mime="text/csv")
elif page == "Evaluation & analytics":
    st.subheader("Evaluation & analytics"); analysis=st.session_state.analysis
    if not analysis: st.info("Run an analysis first from Traffic analysis.")
    else:
        df=analysis["result"]
        if "label" not in df: st.warning("Ground truth is unavailable. Metrics and confusion matrix are not calculated.")
        threshold=st.slider("GNN attack decision threshold",0.0,1.0,0.5,0.01)
        y_true=analysis.get("actual")
        gnn_scores=analysis.get("gnn_scores")
        dqn_scores=analysis.get("dqn_scores")
        if gnn_scores is not None and "gnn_attack_probability" in df:
            df["gnn_threshold_decision"]=np.where(pd.to_numeric(df["gnn_attack_probability"],errors="coerce")>=threshold,"BLOCK","ALLOW")
            if y_true is not None and len(y_true)==len(df):
                valid=np.isfinite(gnn_scores)&np.isfinite(y_true)&np.isin(y_true,[0,1])
                if valid.any():
                    analysis["gnn_metrics"]=binary_metrics(y_true[valid].astype(int),(gnn_scores[valid]>=threshold).astype(int))
                    gnn_scores=gnn_scores.copy(); gnn_scores[~valid]=np.nan
        metrics=[]
        for name,key in [("DQN","dqn_metrics"),("GNN","gnn_metrics")]:
            m=analysis.get(key)
            if m: metrics.append({"Model":name,"Accuracy":m["accuracy"],"Precision":m["precision"],"Recall":m["recall"],"F1":m["f1"],"False positive rate":m["fpr"],"False negative rate":m["fnr"]})
        if analysis.get("dqn") is not None and analysis.get("gnn") is not None and y_true is not None and gnn_scores is not None:
            valid=np.isfinite(y_true)&np.isin(y_true,[0,1])&np.isfinite(gnn_scores)
            fused=((np.asarray(analysis["dqn"])[valid]+(np.asarray(gnn_scores)[valid]>=threshold).astype(int))>=1).astype(int)
            fusion_metrics=binary_metrics(y_true[valid].astype(int),fused) if valid.any() else None
            if fusion_metrics: metrics.append({"Model":"Ensemble (either flags)","Accuracy":fusion_metrics["accuracy"],"Precision":fusion_metrics["precision"],"Recall":fusion_metrics["recall"],"F1":fusion_metrics["f1"],"False positive rate":fusion_metrics["fpr"],"False negative rate":fusion_metrics["fnr"]})
        if metrics:
            st.markdown("#### Metrics (positive class = attack / BLOCK)"); cols=st.columns(6)
            for c,k in zip(cols,["Accuracy","Precision","Recall","F1","False positive rate","False negative rate"]): c.metric(k,f"{metrics[0][k]:.3f}")
            st.dataframe(pd.DataFrame(metrics).set_index("Model").style.format("{:.4f}"),use_container_width=True)
            if len(metrics)>1: st.plotly_chart(px.bar(pd.DataFrame(metrics).melt(id_vars="Model",var_name="Metric",value_name="Score"),x="Metric",y="Score",color="Model",barmode="group",title="DQN vs GNN and ensemble performance",range_y=[0,1]),use_container_width=True)
        if y_true is not None and len(y_true)==len(df):
            valid=np.isfinite(y_true)&np.isin(y_true,[0,1])
            if valid.sum() and len(np.unique(y_true[valid]))==2:
                curve_fig=go.Figure(); pr_fig=go.Figure(); curve_data=[]
                for model_name,scores in (("DQN",dqn_scores),("GNN",gnn_scores)):
                    if scores is None: continue
                    score_array=np.asarray(scores,dtype=float); use=valid & np.isfinite(score_array)
                    if use.sum()==0 or len(np.unique(y_true[use]))<2: continue
                    fpr,tpr,_=roc_curve(y_true[use].astype(int),score_array[use]); auc_value=roc_auc_score(y_true[use].astype(int),score_array[use])
                    prec,rec,_=precision_recall_curve(y_true[use].astype(int),score_array[use]); ap=average_precision_score(y_true[use].astype(int),score_array[use])
                    curve_fig.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name=f"{model_name} ROC AUC={auc_value:.3f}"))
                    pr_fig.add_trace(go.Scatter(x=rec,y=prec,mode="lines",name=f"{model_name} PR AP={ap:.3f}"))
                if curve_fig.data:
                    curve_fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(dash="dash",color="gray")); curve_fig.update_layout(title="ROC curves",xaxis_title="False positive rate",yaxis_title="True positive rate")
                    pr_fig.update_layout(title="Precision–Recall curves",xaxis_title="Recall",yaxis_title="Precision")
                    st.plotly_chart(curve_fig,use_container_width=True); st.plotly_chart(pr_fig,use_container_width=True)
            else: st.info("ROC/PR curves require both ground-truth classes in the scored records.")
        left,right=st.columns(2)
        if "label" in df:
            counts=df["label"].map({0:"Normal",1:"Attack"}).value_counts().rename_axis("Traffic class").reset_index(name="Records"); left.plotly_chart(px.pie(counts,names="Traffic class",values="Records",title="Normal vs attack distribution",hole=.4),use_container_width=True)
        if "dqn_action" in df:
            decisions=(df["dqn_action"].value_counts().reindex(["ALLOW","BLOCK"],fill_value=0).rename_axis("DQN decision").reset_index(name="Records"))
            right.plotly_chart(px.bar(decisions,x="DQN decision",y="Records",color="DQN decision",title="ALLOW vs BLOCK decisions",color_discrete_map={"ALLOW":"#178f73","BLOCK":"#df5b5b"}),use_container_width=True)
        if "gnn_detection" in df:
            st.markdown("#### 3D GNN traffic graph")
            gnn_graph=df.copy()
            gnn_graph["Graph row"]=np.arange(len(gnn_graph))
            gnn_graph["Attack probability"]=pd.to_numeric(gnn_graph.get("gnn_attack_probability",0),errors="coerce").fillna(0)
            numeric_axes=[("Bytes sent","sbytes"),("Bytes received","dbytes"),("Packet rate","rate")]
            axis_columns=[]
            for label,column in numeric_axes:
                if column in gnn_graph:
                    gnn_graph[label]=pd.to_numeric(gnn_graph[column],errors="coerce").fillna(0)
                else:
                    gnn_graph[label]=gnn_graph["Graph row"]
                axis_columns.append(label)
            if len(gnn_graph)>1500:
                gnn_graph=gnn_graph.sample(1500,random_state=7).sort_values("Graph row")
            if "gnn_detection" not in gnn_graph:
                gnn_graph["gnn_detection"]="Scored"
            hover_columns=[c for c in ["proto","state","gnn_detection","gnn_attack_probability"] if c in gnn_graph]
            fig_3d=px.scatter_3d(gnn_graph,x=axis_columns[0],y=axis_columns[1],z=axis_columns[2],color="gnn_detection",color_discrete_map={"Normal":"#178f73","Attack":"#df5b5b","Scored":"#176b87"},hover_data=hover_columns,title="GNN predictions across traffic features",labels={axis_columns[0]:numeric_axes[0][0],axis_columns[1]:numeric_axes[1][0],axis_columns[2]:numeric_axes[2][0]})
            fig_3d.update_traces(marker=dict(size=4,opacity=0.75))
            fig_3d.update_layout(height=650,legend_title_text="GNN prediction",margin=dict(l=0,r=0,t=55,b=0))
            st.plotly_chart(fig_3d,use_container_width=True)
            st.caption("Each point is a scored record; axes show bytes sent, bytes received, and packet rate. The graph is capped at 1,500 plotted records for responsiveness (predictions and table include all scored rows). Attack-category labels are optional and are not needed to display this graph.")
            st.markdown("#### GNN result table")
            gnn_table_columns=[c for c in ["proto","state","sbytes","dbytes","rate","gnn_detection","gnn_attack_probability","label","attack_cat"] if c in df]
            if gnn_table_columns:
                st.dataframe(df[gnn_table_columns],use_container_width=True,hide_index=True)
            else:
                st.info("GNN predictions are available, but there are no traffic columns to display in the result table.")
        cm_metrics=analysis.get("dqn_metrics") or analysis.get("gnn_metrics")
        if cm_metrics: st.plotly_chart(plot_confusion(cm_metrics["confusion"],"Confusion matrix"),use_container_width=True)
        category_metrics=analysis.get("attack_category_metrics")
        if category_metrics is not None: st.markdown("#### Per-attack-category metrics"); st.dataframe(category_metrics,use_container_width=True,hide_index=True)
        category="predicted_attack_cat" if "predicted_attack_cat" in df else ("attack_cat" if "attack_cat" in df else None)
        if category:
            cats=df[category].fillna("Unknown").astype(str).value_counts().rename_axis("Attack category").reset_index(name="Records"); st.plotly_chart(px.bar(cats,x="Attack category",y="Records",title="Attack-category distribution",color="Attack category"),use_container_width=True)
        if "Stime" in df or "Ltime" in df:
            time_column="Stime" if "Stime" in df else "Ltime"
            timeline=df.copy(); timeline[time_column]=pd.to_datetime(timeline[time_column],errors="coerce",unit="s" if pd.api.types.is_numeric_dtype(timeline[time_column]) else None)
            timeline=timeline.dropna(subset=[time_column])
            if not timeline.empty:
                freq=st.selectbox("Timeline aggregation",["1min","5min","15min","1h"],index=1)
                timeline=(timeline.set_index(time_column).resample(freq).size().rename("Records").reset_index())
                st.plotly_chart(px.line(timeline,x=time_column,y="Records",title=f"Traffic timeline ({time_column})"),use_container_width=True)
        st.download_button("Download results CSV",df.to_csv(index=False).encode("utf-8"),file_name="ai_firewall_report.csv",mime="text/csv")
else:
    st.subheader("How the models contribute")
    st.markdown("""
| Component | Role | Training |
|---|---|---|
| Existing DQN | Selects action: `0 = ALLOW`, `1 = BLOCK`; uses saved model and existing preprocessor. | Existing pipeline; tested against `label` when available. |
| Binary GNN | Classifies Normal vs Attack through neighborhood message passing. | Training split only; labels excluded from node features and edges. |
| Attack-category classifier | Predicts specific `attack_cat` classes; it is not the binary DQN. | Training split `attack_cat` labels only. |
""")
    st.markdown("#### Graph design"); st.write("Each record is a node. Features are scaled numeric traffic fields plus one-hot `proto` and `state`. Undirected edges join nearby rows sharing protocol and state. Labels and `attack_cat` are excluded from features and edge construction. Scalers and models are fitted only on training data; test labels do not affect predictions. Uploaded CSVs are inference-only.")
    st.warning("Dataset-based research prototype only; no live network monitoring or packet filtering. DQN actions and GNN classifications are distinct outputs.")