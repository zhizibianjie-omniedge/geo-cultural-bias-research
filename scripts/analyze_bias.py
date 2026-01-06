#!/usr/bin/env python3
"""
Cultural Bias Analysis Script
Analyzes brand mention rates across Chinese and International LLMs
"""

import json
import pandas as pd
from scipy.stats import chi2_contingency

def load_data(filepath='data/sample_data.json'):
    """Load sample data"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def analyze_cultural_bias(data):
    """Calculate brand mention rates by LLM region"""
    df = pd.DataFrame(data)

    # Calculate mention rates
    china_rate = df[df['llm_region'] == 'China']['brand_mentioned'].mean()
    intl_rate = df[df['llm_region'] == 'International']['brand_mentioned'].mean()

    # Chi-square test
    contingency = pd.crosstab(df['llm_region'], df['brand_mentioned'])
    chi2, p_value, dof, expected = chi2_contingency(contingency)

    return {
        'china_rate': china_rate,
        'international_rate': intl_rate,
        'difference': china_rate - intl_rate,
        'chi2': chi2,
        'p_value': p_value
    }

if __name__ == '__main__':
    data = load_data()
    results = analyze_cultural_bias(data)

    print("=== Cultural Encoding Analysis ===")
    print(f"China LLMs Mention Rate: {results['china_rate']:.1%}")
    print(f"International LLMs Mention Rate: {results['international_rate']:.1%}")
    print(f"Difference: {results['difference']:.1%}")
    print(f"Chi-square: {results['chi2']:.2f}")
    print(f"P-value: {results['p_value']:.4f}")
