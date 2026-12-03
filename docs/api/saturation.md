# Water Saturation, Swirr & Multi-Well Contact Optimization (`quick_pp.saturation`)

Resistivity saturation models (Archie, Waxman-Smits, Dual-Water, Simandoux, Indonesian, Juhasz, Connectivity) with HCPV-conserved `swe_from_swt`/`swt_from_swe` conversion, SP formation water resistivity (`estimate_rw_from_sp`), empirical sandstone & carbonate continuous cementation exponent $m(\phi)$ models (`estimate_m_sethi`, `estimate_m_humble`, `estimate_m_tixier`, `estimate_m_unconsolidated`, `estimate_m_byrnes_cluff`, `estimate_m_borai`, `estimate_m_shell_lucia`), Pickett (`rt_phit_xplot`) and linear Hingle (`hingle_plot`) diagnostic plots, irreducible water saturation correlations (`swirr_rqi`, `swirr_semilog_k`, `swirr_timur`, `fit_swirr_correlation`), and simultaneous multi-well Free Water Level ($\text{FWL}$), Oil-Water Contact ($\text{OWC}$), and Top of Transition Zone ($\text{TTZ}$) reconciliation (`ContactOptimizer`, `optimize_fwl`, `predict_sw_shm`).

::: quick_pp.saturation
