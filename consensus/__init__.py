"""
Intelligent Consensus System - Research-Validated Signal Quality
===============================================================

Implements research-validated intelligent consensus based on 2025 findings:
- Optimal 3-7 model combinations with diminishing returns beyond
- Quality-based tiering with intelligent fallbacks  
- Learning loop integration for continuous optimization
- Noise reduction through strategic model selection

Key Research Findings:
- 3-Ensemble: 83.13% vs 4-Ensemble: 81.86% accuracy
- Quality over quantity in model selection
- Statistical noise reduction improves consensus reliability
- Conservative actionability thresholds reduce false positives

Author: T1 (Builder)
Date: 2025-10-30
"""

# Core consensus calculation
from .robust_consensus_calculator import (
    RobustConsensusCalculator,
    ModelSignal,
    ConsensusResult,
    ModelQuality,
    SignalTier
)

# Intelligent model combinations
from .intelligent_model_combinations import (
    IntelligentModelCombinations,
    ModelProfile,
    ModelType,
    MarketCondition,
    OptimalCombination,
    CombinationPerformance
)

# Complete integrated engine
from .tiered_consensus_engine import (
    TieredConsensusEngine,
    ConsensusRequest,
    ConsensusResponse,
    ConsensusMode,
    LearningMode,
    LearningFeedback
)

__all__ = [
    # Core consensus calculation
    'RobustConsensusCalculator',
    'ModelSignal',
    'ConsensusResult',
    'ModelQuality',
    'SignalTier',
    
    # Model combinations
    'IntelligentModelCombinations',
    'ModelProfile',
    'ModelType',
    'MarketCondition',
    'OptimalCombination',
    'CombinationPerformance',
    
    # Integrated engine
    'TieredConsensusEngine',
    'ConsensusRequest',
    'ConsensusResponse',
    'ConsensusMode',
    'LearningMode',
    'LearningFeedback'
]