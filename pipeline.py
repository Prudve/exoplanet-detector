import lightkurve as lk
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def fetch_and_clean_lc(tic_id):
    """Downloads a TESS light curve and removes noise/outliers."""
    try:
        # Search for TESS SPOC high-cadence data
        search_result = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC")
        if len(search_result) == 0:
            return None, "No TESS SPOC light curves found for this target."
        
        # Download the first available sector
        lc = search_result[0].download()
        
        # Clean the dataset: remove NaNs, remove outliers, flatten stellar variability
        lc_clean = lc.remove_nans().remove_outliers(sigma=5)
        lc_flat = lc_clean.flatten(window_length=101)
        return lc_flat, None
    except Exception as e:
        return None, str(e)

def analyze_transit_bls(lc):
    """Applies Box Least Squares periodogram to detect periodic dips."""
    # Define period range search limits (in days)
    period_grid = np.linspace(0.5, 15, 2000)
    
    # Run BLS
    bls = lc.to_periodogram(method="bls", period=period_grid)
    
    # Extract optimal orbital parameters
    best_period = bls.period_at_max_power.value
    best_depth = bls.depth_at_max_power.value
    best_duration = bls.duration_at_max_power.value
    
    # Calculate Signal-to-Noise Ratio (SNR) as a proxy for significance
    max_power = bls.max_power.value
    stats = bls.compute_stats(best_period, best_duration, bls.transit_time_at_max_power)
    snr = max_power / np.std(bls.power.value) # Fallback evaluation metric
    if hasattr(stats, 'snr'):
        snr = stats.snr
        
    return {
        "period": best_period,
        "depth": best_depth,
        "duration": best_duration,
        "snr": float(snr),
        "bls_object": bls
    }

def train_classifier():
    """Trains a quick classification framework to distinguish signals."""
    df = pd.read_csv("mock_data.csv")
    X = df[["transit_depth", "period", "duration", "snr"]]
    y = df["label"]
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    return clf