"""
nlp_module.py — Question topic classification (zero-shot + keyword hybrid)

Improvements:
- Topics: "General"→"Other", added "Deep Learning", "Neural Networks", "Statistics"
- Prompt wrapping: "The student asked: <text>"
- multi_label=True: independent sigmoid scores (better spread)
- Hybrid: if ZS score < 0.30, blend 60% ZS + 40% keyword
- Extended Arabic-English keyword map
"""
from __future__ import annotations

CANDIDATE_TOPICS = [
    "Computer Vision", "Deep Learning", "Neural Networks",
    "Machine Learning", "Statistics", "Data Science",
    "Mathematics", "Programming", "Physics", "Other",
]

ZS_MODEL_ID      = "facebook/bart-large-mnli"
_HYBRID_THRESHOLD = 0.30
_pipeline_cache: dict = {}


def classify_topic(text: str,
                   topics: list[str] | None = None,
                   multi_label: bool = True) -> dict:
    if not text or not text.strip():
        return {"success": False, "topic": "Other", "confidence": 0.0,
                "all_scores": {}, "message": "⚠️ Empty text provided."}

    labels  = topics or CANDIDATE_TOPICS
    wrapped = f"The student asked: {text.strip()}"

    try:
        classifier = _load_pipeline()
        result     = classifier(wrapped, candidate_labels=labels, multi_label=multi_label)

        top_label = result["labels"][0]
        top_score = float(result["scores"][0])
        all_scores = {l: round(float(s), 4)
                      for l, s in zip(result["labels"], result["scores"])}

        if top_score < _HYBRID_THRESHOLD:
            kw      = _keyword_scores(text, labels)
            blended = {l: round(0.6 * all_scores.get(l, 0) + 0.4 * kw.get(l, 0), 4)
                       for l in labels}
            top_label = max(blended, key=blended.get)
            top_score = blended[top_label]
            all_scores = blended

        return {"success": True, "topic": top_label,
                "confidence": round(top_score, 4), "all_scores": all_scores,
                "message": f"✅ '{top_label}' ({top_score*100:.1f}%)"}

    except ImportError:
        t = _keyword_fallback(text, labels)
        return {"success": False, "topic": t, "confidence": 0.0,
                "all_scores": {}, "message": "⚠️ Transformers not available — keyword fallback."}
    except Exception as e:
        t = _keyword_fallback(text, labels)
        return {"success": False, "topic": t, "confidence": 0.0,
                "all_scores": {}, "message": f"❌ {e}"}


def preload_model() -> bool:
    try:
        _load_pipeline()
        return True
    except Exception as e:
        print(f"[nlp_module] preload failed: {e}")
        return False


def get_topic_emoji(topic: str) -> str:
    return {
        "Computer Vision":  "👁️", "Deep Learning":    "🧠",
        "Neural Networks":  "🕸️", "Machine Learning": "🤖",
        "Statistics":       "📈", "Data Science":     "📊",
        "Mathematics":      "🔢", "Programming":      "💻",
        "Physics":          "⚛️", "Other":            "💬",
        "General":          "💬",
    }.get(topic, "❓")


def _load_pipeline():
    if ZS_MODEL_ID not in _pipeline_cache:
        from transformers import pipeline
        print(f"[nlp_module] Loading '{ZS_MODEL_ID}' …")
        _pipeline_cache[ZS_MODEL_ID] = pipeline(
            "zero-shot-classification", model=ZS_MODEL_ID, device=-1)
        print("[nlp_module] ✅ Ready.")
    return _pipeline_cache[ZS_MODEL_ID]


_KEYWORD_MAP = {
    "Computer Vision":  ["image","pixel","convolution","cnn","detection","recognition",
                         "camera","vision","bounding box","segmentation","object","yolo",
                         "opencv","feature map","pooling","stride","roi","optical flow",
                         "صورة","كاميرا","كشف","تمييز","هيستوغرام"],
    "Deep Learning":    ["deep learning","transformer","attention","bert","gpt","encoder",
                         "decoder","embedding","fine-tune","pretrained","resnet","vgg",
                         "efficientnet","batch norm","dropout","relu","softmax",
                         "تعلم عميق","طبقات","شبكة عميقة","مُدرَّب مسبقاً"],
    "Neural Networks":  ["neural","neuron","perceptron","activation","hidden layer",
                         "weights","bias","backpropagation","gradient","loss function",
                         "recurrent","lstm","gru","rnn","forward pass","backward pass",
                         "شبكة","طبقة","تدريب","انتشار للخلف","وزن"],
    "Machine Learning": ["machine learning","training","epoch","overfitting","regularization",
                         "feature","model","accuracy","svm","random forest","decision tree",
                         "knn","clustering","k-means","pca","regression","classification",
                         "cross-validation","تعلم الآلة","نموذج","دقة"],
    "Statistics":       ["statistics","mean","median","variance","std","distribution",
                         "normal distribution","probability","hypothesis","p-value",
                         "confidence interval","correlation","t-test","chi-square","bayes",
                         "إحصاء","توزيع","احتمال","متوسط"],
    "Data Science":     ["data","dataset","pandas","analysis","plot","visualization",
                         "csv","dataframe","preprocessing","missing values","numpy",
                         "matplotlib","seaborn","feature engineering","pipeline",
                         "بيانات","تحليل","معالجة البيانات"],
    "Mathematics":      ["matrix","vector","derivative","integral","linear","algebra",
                         "calculus","eigenvalue","fourier","norm","dot product","determinant",
                         "مصفوفة","مشتقة","تفاضل","متجه"],
    "Programming":      ["code","function","loop","variable","class","python","algorithm",
                         "debug","syntax","library","pytorch","tensorflow","keras","api",
                         "كود","برمجة","دالة","متغير"],
    "Physics":          ["force","energy","velocity","quantum","wave","particle","gravity",
                         "optics","electromagnetic","photon","فيزياء","قوة","طاقة","موجة"],
}


def _keyword_scores(text: str, labels: list[str]) -> dict:
    tl = text.lower()
    raw   = {l: sum(kw in tl for kw in _KEYWORD_MAP.get(l, [])) for l in labels}
    total = sum(raw.values()) or 1
    return {l: round(raw[l] / total, 4) for l in labels}


def _keyword_fallback(text: str, labels: list[str]) -> str:
    tl     = text.lower()
    scores = {l: sum(kw in tl for kw in _KEYWORD_MAP.get(l, [])) for l in labels}
    best   = max(scores, key=scores.get)
    default = "Other" if "Other" in labels else (labels[-1] if labels else "Other")
    return best if scores[best] > 0 else default
