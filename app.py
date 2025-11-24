import streamlit as st
import pandas as pd
from src.recommender import Recommender

st.set_page_config(page_title="Audible Insights", layout="wide")

@st.cache_resource
def get_rec():
    return Recommender()

def show_table(df: pd.DataFrame, caption: str):
    st.markdown(f"**{caption}**")
    st.dataframe(df.reset_index(drop=True))

def main():
    st.title("🔎 Audible Insights — Intelligent Book Recommendations")
    st.caption("Content-based, cluster-aware, and hybrid recommendations.")

    try:
        rec = get_rec()
    except Exception as e:
        st.error(f"Startup error: {e}")
        st.stop()

    st.sidebar.header("Search")
    mode = st.sidebar.selectbox("Mode", ["By Title (content)","By Title (hybrid)","By Title (cluster)","By Genre"])
    k = st.sidebar.slider("How many results?", min_value=5, max_value=30, value=10, step=1)

    if mode in {"By Title (content)","By Title (hybrid)","By Title (cluster)"}:
        title = st.text_input("Enter a book title")
        go = st.button("Recommend")
        if go:
            if not title.strip():
                st.warning("Type a title.")
            else:
                try:
                    if mode == "By Title (content)":
                        df = rec.recommend_by_title(title, k=k)
                    elif mode == "By Title (cluster)":
                        df = rec.recommend_by_cluster(title, k=k)
                    else:
                        alpha = st.sidebar.slider("Hybrid content weight (α)", 0.0, 1.0, 0.7, 0.05)
                        df = rec.recommend_hybrid(title, k=k, alpha=alpha)
                    show_table(df, "Recommendations")
                except Exception as e:
                    st.error(str(e))
    else:
        genre = st.text_input("Enter a genre (e.g., Thriller, Science Fiction)")
        go = st.button("Recommend")
        if go:
            if not genre.strip():
                st.warning("Type a genre.")
            else:
                try:
                    df = rec.recommend_by_genre(genre, k=k)
                    show_table(df, "Top picks in genre")
                except Exception as e:
                    st.error(str(e))

    with st.expander("Dataset preview"):
        try:
            df = get_rec().df.head(50)
            st.dataframe(df[["title","author","rating","num_reviews","price","genre"]])
        except Exception as e:
            st.info(f"Preview unavailable: {e}")

if __name__ == "__main__":
    main()
