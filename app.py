import streamlit as st
import matplotlib.pyplot as plt
from pipeline import fetch_and_clean_lc, analyze_transit_bls, train_classifier

st.set_page_config(page_title="AI Exoplanet Detector", layout="wide")

st.title("🪐 AI-Enabled Exoplanet Detection Pipeline")
st.markdown("Automated detection and classification of exoplanetary transits from noisy TESS light curve data.")

# Sidebar Controls
st.sidebar.header("Target Selection")
tic_input = st.sidebar.text_input("Enter TESS Target ID (TIC)", value="25155310") # Example: WASP-126b candidate host

if st.sidebar.button("Run Analytics Pipeline"):
    with st.spinner("Fetching data from MAST Archive and running AI classification..."):
        
        # 1. Pipeline Execution: Fetch and Detrend
        lc, error = fetch_and_clean_lc(tic_input)
        
        if error:
            st.error(f"Pipeline Error: {error}")
        else:
            # 2. Analytics: BLS Signal Hunting
            results = analyze_transit_bls(lc)
            
            # 3. Machine Learning: Classify the Event
            clf = train_classifier()
            feature_vector = [[results["depth"], results["period"], results["duration"], results["snr"]]]
            prediction = clf.predict(feature_vector)[0]
            probabilities = clf.predict_proba(feature_vector)[0]
            confidence = max(probabilities) * 100

            # Layout results on dashboard
            st.success("Data evaluation complete!")
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Classification", prediction.upper())
            col2.metric("Confidence Level", f"{confidence:.1f}%")
            col3.metric("Signal Significance (SNR)", f"{results['snr']:.2f}")
            col4.metric("Estimated Period", f"{results['period']:.4f} days")
            
            st.markdown("---")
            st.subheader("Extracted Properties Estimation")
            
            col_a, col_b = st.columns(2)
            col_a.write(f"**Transit Depth (Relative Flux Drop):** {results['depth']:.6f}")
            col_b.write(f"**Transit Duration:** {results['duration']:.4f} days")

            # 4. Data Visualization
            st.markdown("---")
            st.subheader("Light Curve Visualization Diagrams")
            
            fig, ax = plt.subplots(2, 1, figsize=(10, 8))
            
            # Raw Flat Time Series Plot
            ax[0].scatter(lc.time.value, lc.flux.value, s=1, color="black", alpha=0.5)
            ax[0].set_title("Flattened Detrended Light Curve Time Series")
            ax[0].set_xlabel("Time (BJD - 2457000)")
            ax[0].set_ylabel("Normalized Flux")
            
            # Folded Light Curve Plot showing the dip shape
            folded_lc = lc.fold(period=results["period"])
            ax[1].scatter(folded_lc.time.value, folded_lc.flux.value, s=1, color="blue", alpha=0.4)
            ax[1].set_title(f"Phase Folded Light Curve at Period: {results['period']:.4f} days")
            ax[1].set_xlabel("Phase (Days)")
            ax[1].set_ylabel("Normalized Flux")
            
            plt.tight_layout()
            st.pyplot(fig)