"""Green vegetative (GV) compartment of Modvege (Jouven et al., 2006), written for batched tensors."""
import torch


def fclai(SLA, AGB, percentLAM):
    """Leaf area index from specific leaf area, biomass (kg DM/ha) and lamina fraction."""
    return SLA * (AGB * 0.1) * percentLAM


def fPARi(PARi, alpha_PAR):
    """Light restriction: 1 below 5 MJ/m2, then a linear decrease."""
    return torch.where(PARi < 5, 1.0, torch.clamp(1 - alpha_PAR * (PARi - 5), min=0.0))


def fT(T, T0, T1, T2):
    """Temperature factor with base (T0), lower optimum (T1) and upper optimum (T2)."""
    result = torch.zeros_like(T)
    result = torch.where((T < T0) | (T >= 40), 0.0, result)
    result = torch.where((T >= T0) & (T < T1), (T - T0) / (T1 - T0), result)
    result = torch.where((T >= T1) & (T < T2), 1.0, result)
    result = torch.where((T >= T2) & (T < 40), (40 - T) / (40 - T2), result)
    return result


def fsea(maxSEA, minSEA, SumT, ST2, ST1):
    """Seasonal factor as a function of the temperature sum since 1 January."""
    result = torch.zeros_like(SumT)
    result = torch.where((SumT < 200) | (SumT >= ST2), minSEA, result)
    result = torch.where((SumT >= 200) & (SumT < ST1 - 200),
                         minSEA + (maxSEA - minSEA) * (SumT - 200) / (ST1 - 400),
                         result)
    result = torch.where((SumT >= ST1 - 200) & (SumT < ST1 - 100), maxSEA, result)
    result = torch.where((SumT >= ST1 - 100) & (SumT < ST2),
                         maxSEA + (minSEA - maxSEA) * (SumT - ST1 + 100) / (ST2 - ST1 + 100),
                         result)
    return result
