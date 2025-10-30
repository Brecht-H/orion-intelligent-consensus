"""
Intelligent Model Combinations - Research-Validated Ensemble Optimization

This module implements optimal model combinations based on 2025 research findings showing
that 3-ensemble achieves 83.13% accuracy vs 4-ensemble at 81.86% accuracy. The system
dynamically selects the best model combinations for different signal tiers and market conditions.

Key Features:
- Research-validated ensemble sizes (3-7 models optimal)
- Quality-based model tier combinations
- Dynamic combination selection based on market conditions
- Performance tracking and adaptive selection
- Signal tier-specific optimization strategies

Research Foundation:
- 3-Ensemble: 83.13% vs 4-Ensemble: 81.86% accuracy
- Quality diversity over quantity
- Complementary model selection strategies
"""

import asyncio
import logging
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import numpy as np
from collections import defaultdict, deque
import itertools
from sklearn.metrics import accuracy_score, precision_score, recall_score

from .robust_consensus_calculator import ModelQuality, SignalTier, ModelSignal

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Model types for ensemble diversity"""
    TECHNICAL_ANALYSIS = "technical_analysis"
    SENTIMENT_ANALYSIS = "sentiment_analysis" 
    FUNDAMENTAL_ANALYSIS = "fundamental_analysis"
    MACHINE_LEARNING = "machine_learning"
    DEEP_LEARNING = "deep_learning"
    STATISTICAL = "statistical"
    NEWS_ANALYSIS = "news_analysis"
    SOCIAL_SENTIMENT = "social_sentiment"
    WHALE_TRACKING = "whale_tracking"
    OPTIONS_FLOW = "options_flow"


class MarketCondition(Enum):
    """Market condition types for adaptive selection"""
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    SIDEWAYS = "sideways"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"
    NEWS_DRIVEN = "news_driven"
    TECHNICAL_BREAKOUT = "technical_breakout"


@dataclass
class ModelProfile:
    """Comprehensive model profile for intelligent selection"""
    model_id: str
    model_type: ModelType
    quality_tier: ModelQuality
    specialization: List[str]  # Market conditions where model excels
    historical_accuracy: float
    avg_confidence: float
    response_time_ms: float
    last_updated: datetime
    performance_metrics: Dict[str, float] = field(default_factory=dict)
    correlation_matrix: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CombinationPerformance:
    """Performance tracking for model combinations"""
    combination_id: str
    model_ids: List[str]
    signal_tier: SignalTier
    market_condition: MarketCondition
    accuracy: float
    precision: float
    recall: float
    avg_confidence: float
    total_predictions: int
    correct_predictions: int
    last_used: datetime
    performance_trend: List[float] = field(default_factory=list)


@dataclass
class OptimalCombination:
    """Optimal model combination recommendation"""
    combination_id: str
    model_ids: List[str]
    expected_accuracy: float
    confidence_level: float
    diversity_score: float
    quality_distribution: Dict[str, int]
    reasoning: str
    market_conditions: List[MarketCondition]
    signal_tier: SignalTier
    timestamp: datetime


class IntelligentModelCombinations:
    """
    Advanced model combination selector that uses research-validated ensemble
    optimization to select the best 3-7 model combinations for different scenarios.
    """
    
    def __init__(self,
                 min_ensemble_size: int = 3,
                 max_ensemble_size: int = 7,
                 max_correlation_threshold: float = 0.7,
                 performance_window_days: int = 30,
                 diversity_weight: float = 0.3):
        """
        Initialize intelligent model combinations system.
        
        Args:
            min_ensemble_size: Minimum models in ensemble (research shows 3 minimum)
            max_ensemble_size: Maximum models in ensemble (research shows 7 optimal max)
            max_correlation_threshold: Maximum correlation between models (0.7 = 70%)
            performance_window_days: Days to look back for performance metrics
            diversity_weight: Weight given to diversity vs pure performance (0.3 = 30%)
        """
        self.min_ensemble_size = min_ensemble_size
        self.max_ensemble_size = max_ensemble_size
        self.max_correlation_threshold = max_correlation_threshold
        self.performance_window_days = performance_window_days
        self.diversity_weight = diversity_weight
        
        # Model registry and performance tracking
        self.model_profiles: Dict[str, ModelProfile] = {}
        self.combination_performance: Dict[str, CombinationPerformance] = {}
        self.performance_history = deque(maxlen=10000)
        
        # Research-validated combination strategies
        self.tier_strategies = {
            SignalTier.TIER_1: self._tier_1_strategy,  # Premium + High quality focus
            SignalTier.TIER_2: self._tier_2_strategy,  # Balanced quality approach  
            SignalTier.TIER_3: self._tier_3_strategy,  # Diverse type approach
            SignalTier.TIER_4: self._tier_4_strategy   # Volume-based approach
        }
        
        # Market condition adaptations
        self.market_adaptations = {
            MarketCondition.TRENDING_UP: ['technical_analysis', 'sentiment_analysis'],
            MarketCondition.TRENDING_DOWN: ['technical_analysis', 'fundamental_analysis'],
            MarketCondition.SIDEWAYS: ['statistical', 'machine_learning'],
            MarketCondition.HIGH_VOLATILITY: ['technical_analysis', 'news_analysis'],
            MarketCondition.LOW_VOLATILITY: ['fundamental_analysis', 'statistical'],
            MarketCondition.NEWS_DRIVEN: ['news_analysis', 'sentiment_analysis'],
            MarketCondition.TECHNICAL_BREAKOUT: ['technical_analysis', 'whale_tracking']
        }
        
        logger.info(f"Initialized IntelligentModelCombinations with {min_ensemble_size}-{max_ensemble_size} ensemble size")

    async def register_model(self, profile: ModelProfile) -> None:
        """Register a new model profile for combination selection"""
        self.model_profiles[profile.model_id] = profile
        logger.info(f"Registered model {profile.model_id} ({profile.model_type.value}, {profile.quality_tier.value})")

    async def get_optimal_combination(self,
                                    signal_tier: SignalTier,
                                    market_condition: MarketCondition,
                                    available_models: Optional[List[str]] = None,
                                    asset: str = None) -> OptimalCombination:
        """
        Get optimal model combination for given signal tier and market conditions.
        
        Args:
            signal_tier: Target signal tier (TIER_1 to TIER_4)
            market_condition: Current market condition
            available_models: List of available model IDs (None = all models)
            asset: Asset being analyzed for asset-specific optimization
            
        Returns:
            OptimalCombination with best model selection
        """
        try:
            # Filter available models
            candidate_models = await self._filter_candidate_models(
                available_models, signal_tier, market_condition
            )
            
            if len(candidate_models) < self.min_ensemble_size:
                return await self._create_fallback_combination(
                    candidate_models, signal_tier, market_condition
                )
            
            # Apply tier-specific strategy
            strategy_func = self.tier_strategies[signal_tier]
            combinations = await strategy_func(candidate_models, market_condition)
            
            # Evaluate and rank combinations
            evaluated_combinations = await self._evaluate_combinations(
                combinations, signal_tier, market_condition
            )
            
            if not evaluated_combinations:
                return await self._create_fallback_combination(
                    candidate_models, signal_tier, market_condition
                )
            
            # Select best combination
            best_combination = evaluated_combinations[0]
            
            # Create result
            result = OptimalCombination(
                combination_id=best_combination['id'],
                model_ids=best_combination['models'],
                expected_accuracy=best_combination['expected_accuracy'],
                confidence_level=best_combination['confidence'],
                diversity_score=best_combination['diversity'],
                quality_distribution=self._calculate_quality_distribution(best_combination['models']),
                reasoning=best_combination['reasoning'],
                market_conditions=[market_condition],
                signal_tier=signal_tier,
                timestamp=datetime.utcnow()
            )
            
            # Track selection for learning
            await self._track_combination_selection(result)
            
            logger.info(f"Selected optimal combination for {signal_tier.name}: "
                       f"{len(result.model_ids)} models, expected accuracy: {result.expected_accuracy:.3f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error getting optimal combination: {str(e)}")
            return await self._create_fallback_combination(
                list(self.model_profiles.keys())[:3], signal_tier, market_condition
            )

    async def _filter_candidate_models(self,
                                     available_models: Optional[List[str]],
                                     signal_tier: SignalTier, 
                                     market_condition: MarketCondition) -> List[str]:
        """Filter models based on availability, quality, and market adaptation"""
        # Start with available models or all models
        if available_models:
            candidates = [m for m in available_models if m in self.model_profiles]
        else:
            candidates = list(self.model_profiles.keys())
        
        # Filter by minimum quality requirements per tier
        quality_requirements = {
            SignalTier.TIER_1: [ModelQuality.PREMIUM, ModelQuality.HIGH],
            SignalTier.TIER_2: [ModelQuality.PREMIUM, ModelQuality.HIGH, ModelQuality.MEDIUM],
            SignalTier.TIER_3: [ModelQuality.HIGH, ModelQuality.MEDIUM, ModelQuality.STANDARD],
            SignalTier.TIER_4: [ModelQuality.MEDIUM, ModelQuality.STANDARD]
        }
        
        required_qualities = quality_requirements[signal_tier]
        quality_filtered = [
            m for m in candidates 
            if self.model_profiles[m].quality_tier in required_qualities
        ]
        
        # Prefer models adapted to market condition
        market_adapted_types = self.market_adaptations.get(market_condition, [])
        
        # Prioritize market-adapted models but don't exclude others
        adapted_models = [
            m for m in quality_filtered
            if self.model_profiles[m].model_type.value in market_adapted_types
        ]
        
        other_models = [
            m for m in quality_filtered
            if self.model_profiles[m].model_type.value not in market_adapted_types
        ]
        
        # Return adapted models first, then others
        return adapted_models + other_models

    async def _tier_1_strategy(self, 
                             candidate_models: List[str],
                             market_condition: MarketCondition) -> List[List[str]]:
        """Tier 1 strategy: Focus on premium/high quality with research-optimal 3-ensemble"""
        premium_models = [
            m for m in candidate_models
            if self.model_profiles[m].quality_tier == ModelQuality.PREMIUM
        ]
        
        high_models = [
            m for m in candidate_models  
            if self.model_profiles[m].quality_tier == ModelQuality.HIGH
        ]
        
        # Research shows 3-ensemble optimal for highest tier
        combinations = []
        
        # Prefer 3 premium models if available
        if len(premium_models) >= 3:
            for combo in itertools.combinations(premium_models, 3):
                if await self._check_diversity(list(combo)):
                    combinations.append(list(combo))
        
        # Mix premium + high quality
        all_top_models = premium_models + high_models
        if len(all_top_models) >= 3:
            for combo in itertools.combinations(all_top_models, 3):
                if await self._check_diversity(list(combo)):
                    combinations.append(list(combo))
        
        return combinations[:10]  # Limit evaluation set

    async def _tier_2_strategy(self,
                             candidate_models: List[str], 
                             market_condition: MarketCondition) -> List[List[str]]:
        """Tier 2 strategy: Balanced approach with 3-4 models"""
        combinations = []
        
        # Try 3-model combinations first (research optimal)
        for combo in itertools.combinations(candidate_models, 3):
            if await self._check_diversity(list(combo)):
                combinations.append(list(combo))
        
        # Try 4-model combinations for additional coverage
        if len(candidate_models) >= 4:
            for combo in itertools.combinations(candidate_models, 4):
                if await self._check_diversity(list(combo)):
                    combinations.append(list(combo))
        
        return combinations[:15]

    async def _tier_3_strategy(self,
                             candidate_models: List[str],
                             market_condition: MarketCondition) -> List[List[str]]:
        """Tier 3 strategy: Diverse type approach with 4-5 models"""
        combinations = []
        
        # Group by model type for diversity
        type_groups = defaultdict(list)
        for model_id in candidate_models:
            model_type = self.model_profiles[model_id].model_type
            type_groups[model_type].append(model_id)
        
        # Try to get diverse type combinations
        for size in [4, 5, 3]:  # Prefer 4-5, fallback to 3
            if len(type_groups) >= size:
                for type_combo in itertools.combinations(type_groups.keys(), size):
                    # Pick one model from each type
                    model_combo = []
                    for model_type in type_combo:
                        # Pick best model from this type
                        type_models = type_groups[model_type]
                        best_model = max(type_models, 
                                       key=lambda m: self.model_profiles[m].historical_accuracy)
                        model_combo.append(best_model)
                    
                    if await self._check_diversity(model_combo):
                        combinations.append(model_combo)
        
        return combinations[:12]

    async def _tier_4_strategy(self,
                             candidate_models: List[str],
                             market_condition: MarketCondition) -> List[List[str]]:
        """Tier 4 strategy: Volume-based approach with 5-7 models"""
        combinations = []
        
        # Try larger ensembles for broader coverage
        for size in [5, 6, 7, 4, 3]:  # Prefer larger, fallback smaller
            if len(candidate_models) >= size:
                for combo in itertools.combinations(candidate_models, size):
                    if await self._check_diversity(list(combo)):
                        combinations.append(list(combo))
                
                # Limit combinations per size to avoid explosion
                if len(combinations) >= 20:
                    break
        
        return combinations[:20]

    async def _check_diversity(self, model_ids: List[str]) -> bool:
        """Check if model combination has sufficient diversity"""
        if len(model_ids) < 2:
            return True
        
        # Check correlation constraints
        for i, model1 in enumerate(model_ids):
            for model2 in model_ids[i+1:]:
                correlation = self.model_profiles[model1].correlation_matrix.get(model2, 0.0)
                if abs(correlation) > self.max_correlation_threshold:
                    return False
        
        # Check type diversity (prefer different types)
        types = set(self.model_profiles[m].model_type for m in model_ids)
        if len(model_ids) > 2 and len(types) < 2:
            return False  # Need at least 2 different types for 3+ models
        
        return True

    async def _evaluate_combinations(self,
                                   combinations: List[List[str]],
                                   signal_tier: SignalTier,
                                   market_condition: MarketCondition) -> List[Dict[str, Any]]:
        """Evaluate and rank model combinations"""
        evaluated = []
        
        for combo in combinations:
            if not combo:
                continue
                
            # Calculate expected performance
            expected_accuracy = await self._calculate_expected_accuracy(combo, market_condition)
            confidence = await self._calculate_combination_confidence(combo)
            diversity = await self._calculate_diversity_score(combo)
            
            # Historical performance if available
            combo_id = "_".join(sorted(combo))
            historical_perf = self.combination_performance.get(combo_id)
            
            # Adjust for historical performance
            if historical_perf and historical_perf.total_predictions > 10:
                # Weight historical vs expected
                historical_weight = min(0.6, historical_perf.total_predictions / 100)
                expected_accuracy = (expected_accuracy * (1 - historical_weight) + 
                                   historical_perf.accuracy * historical_weight)
            
            # Combined score (performance + diversity)
            combined_score = (expected_accuracy * (1 - self.diversity_weight) + 
                            diversity * self.diversity_weight)
            
            reasoning = await self._generate_combination_reasoning(
                combo, expected_accuracy, diversity, signal_tier
            )
            
            evaluated.append({
                'id': combo_id,
                'models': combo,
                'expected_accuracy': expected_accuracy,
                'confidence': confidence,
                'diversity': diversity,
                'combined_score': combined_score,
                'reasoning': reasoning
            })
        
        # Sort by combined score
        evaluated.sort(key=lambda x: x['combined_score'], reverse=True)
        return evaluated

    async def _calculate_expected_accuracy(self, 
                                         model_ids: List[str],
                                         market_condition: MarketCondition) -> float:
        """Calculate expected accuracy for model combination"""
        if not model_ids:
            return 0.0
        
        # Base accuracy from individual models
        base_accuracies = []
        for model_id in model_ids:
            profile = self.model_profiles[model_id]
            base_accuracy = profile.historical_accuracy
            
            # Adjust for market condition specialization
            if market_condition.value in profile.specialization:
                base_accuracy *= 1.1  # 10% boost for specialization
            
            base_accuracies.append(base_accuracy)
        
        # Research-based ensemble boost calculation
        # 3-ensemble gets optimal boost, 4+ gets diminishing returns
        if len(model_ids) == 3:
            ensemble_boost = 0.05  # 5% boost for optimal size
        elif len(model_ids) == 4:
            ensemble_boost = 0.03  # 3% boost
        elif len(model_ids) <= 7:
            ensemble_boost = 0.02  # 2% boost
        else:
            ensemble_boost = 0.0   # No boost for oversized ensembles
        
        # Calculate weighted average with ensemble boost
        avg_accuracy = np.mean(base_accuracies)
        expected_accuracy = min(0.95, avg_accuracy + ensemble_boost)
        
        return expected_accuracy

    async def _calculate_combination_confidence(self, model_ids: List[str]) -> float:
        """Calculate confidence level for model combination"""
        if not model_ids:
            return 0.0
        
        confidences = [self.model_profiles[m].avg_confidence for m in model_ids]
        
        # Use harmonic mean for conservative estimate
        harmonic_mean = len(confidences) / sum(1/c for c in confidences if c > 0)
        return min(1.0, harmonic_mean)

    async def _calculate_diversity_score(self, model_ids: List[str]) -> float:
        """Calculate diversity score for model combination"""
        if len(model_ids) < 2:
            return 0.0
        
        # Type diversity
        types = set(self.model_profiles[m].model_type for m in model_ids)
        type_diversity = len(types) / len(ModelType)
        
        # Quality diversity  
        qualities = set(self.model_profiles[m].quality_tier for m in model_ids)
        quality_diversity = len(qualities) / len(ModelQuality)
        
        # Correlation diversity (lower correlation = higher diversity)
        correlations = []
        for i, model1 in enumerate(model_ids):
            for model2 in model_ids[i+1:]:
                corr = self.model_profiles[model1].correlation_matrix.get(model2, 0.0)
                correlations.append(abs(corr))
        
        correlation_diversity = 1.0 - (np.mean(correlations) if correlations else 0.0)
        
        # Combined diversity score
        diversity_score = (type_diversity * 0.4 + 
                          quality_diversity * 0.2 + 
                          correlation_diversity * 0.4)
        
        return diversity_score

    def _calculate_quality_distribution(self, model_ids: List[str]) -> Dict[str, int]:
        """Calculate quality tier distribution in combination"""
        distribution = defaultdict(int)
        for model_id in model_ids:
            quality = self.model_profiles[model_id].quality_tier.value
            distribution[quality] += 1
        return dict(distribution)

    async def _generate_combination_reasoning(self,
                                            model_ids: List[str],
                                            expected_accuracy: float,
                                            diversity: float,
                                            signal_tier: SignalTier) -> str:
        """Generate reasoning for model combination selection"""
        reasoning = f"Selected {len(model_ids)}-model ensemble for {signal_tier.name} "
        reasoning += f"(expected accuracy: {expected_accuracy:.1%}). "
        
        # Add model types
        types = set(self.model_profiles[m].model_type.value for m in model_ids)
        reasoning += f"Types: {', '.join(types)}. "
        
        # Add quality distribution
        qualities = [self.model_profiles[m].quality_tier.value for m in model_ids]
        quality_counts = defaultdict(int)
        for q in qualities:
            quality_counts[q] += 1
        quality_str = ", ".join([f"{k}: {v}" for k, v in quality_counts.items()])
        reasoning += f"Quality: {quality_str}. "
        
        # Add diversity info
        reasoning += f"Diversity score: {diversity:.2f}."
        
        return reasoning

    async def _track_combination_selection(self, combination: OptimalCombination) -> None:
        """Track combination selection for learning loop"""
        self.performance_history.append({
            'timestamp': combination.timestamp,
            'combination_id': combination.combination_id,
            'signal_tier': combination.signal_tier,
            'expected_accuracy': combination.expected_accuracy,
            'model_count': len(combination.model_ids)
        })

    async def _create_fallback_combination(self,
                                         available_models: List[str],
                                         signal_tier: SignalTier,
                                         market_condition: MarketCondition) -> OptimalCombination:
        """Create fallback combination when optimal selection fails"""
        # Take best available models up to min ensemble size
        best_models = sorted(available_models, 
                           key=lambda m: self.model_profiles[m].historical_accuracy,
                           reverse=True)[:self.min_ensemble_size]
        
        expected_accuracy = 0.5  # Conservative fallback estimate
        if best_models:
            accuracies = [self.model_profiles[m].historical_accuracy for m in best_models]
            expected_accuracy = np.mean(accuracies)
        
        return OptimalCombination(
            combination_id="_".join(sorted(best_models)),
            model_ids=best_models,
            expected_accuracy=expected_accuracy,
            confidence_level=0.5,
            diversity_score=0.5,
            quality_distribution=self._calculate_quality_distribution(best_models),
            reasoning=f"Fallback combination: {len(best_models)} best available models",
            market_conditions=[market_condition],
            signal_tier=signal_tier,
            timestamp=datetime.utcnow()
        )

    async def update_model_performance(self, 
                                     model_id: str,
                                     accuracy: float,
                                     confidence: float) -> None:
        """Update model performance metrics for adaptive selection"""
        if model_id in self.model_profiles:
            profile = self.model_profiles[model_id]
            
            # Update running averages
            profile.historical_accuracy = (profile.historical_accuracy * 0.9 + accuracy * 0.1)
            profile.avg_confidence = (profile.avg_confidence * 0.9 + confidence * 0.1)
            profile.last_updated = datetime.utcnow()
            
            logger.debug(f"Updated performance for {model_id}: {accuracy:.3f} accuracy")

    async def update_combination_performance(self,
                                           combination_id: str,
                                           was_correct: bool,
                                           confidence: float,
                                           signal_tier: SignalTier,
                                           market_condition: MarketCondition) -> None:
        """Update performance tracking for model combinations"""
        if combination_id not in self.combination_performance:
            # Initialize new combination tracking
            self.combination_performance[combination_id] = CombinationPerformance(
                combination_id=combination_id,
                model_ids=combination_id.split("_"),
                signal_tier=signal_tier,
                market_condition=market_condition,
                accuracy=0.0,
                precision=0.0,
                recall=0.0,
                avg_confidence=confidence,
                total_predictions=0,
                correct_predictions=0,
                last_used=datetime.utcnow()
            )
        
        perf = self.combination_performance[combination_id]
        perf.total_predictions += 1
        if was_correct:
            perf.correct_predictions += 1
        
        # Update accuracy
        perf.accuracy = perf.correct_predictions / perf.total_predictions
        
        # Update confidence average
        perf.avg_confidence = (perf.avg_confidence * 0.9 + confidence * 0.1)
        
        # Track performance trend
        perf.performance_trend.append(1.0 if was_correct else 0.0)
        if len(perf.performance_trend) > 50:  # Keep last 50 predictions
            perf.performance_trend.pop(0)
        
        perf.last_used = datetime.utcnow()
        
        logger.debug(f"Updated combination {combination_id}: {perf.accuracy:.3f} accuracy "
                    f"({perf.correct_predictions}/{perf.total_predictions})")

    async def get_performance_statistics(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics"""
        if not self.combination_performance:
            return {}
        
        all_combinations = list(self.combination_performance.values())
        
        return {
            'total_combinations_tracked': len(all_combinations),
            'avg_combination_accuracy': np.mean([c.accuracy for c in all_combinations]),
            'best_combination_accuracy': max([c.accuracy for c in all_combinations]),
            'total_predictions': sum([c.total_predictions for c in all_combinations]),
            'selections_last_24h': len([
                h for h in self.performance_history 
                if (datetime.utcnow() - h['timestamp']).total_seconds() < 86400
            ]),
            'avg_ensemble_size': np.mean([
                h['model_count'] for h in self.performance_history
            ]) if self.performance_history else 0
        }