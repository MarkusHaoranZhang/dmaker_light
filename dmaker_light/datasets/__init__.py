"""Three datasets for D-MAKER evaluation (paper Section 5.1.1).

* ``synthetic``  : controlled Dirichlet sensors for stress-testing core
                   mechanisms (Table 4 row 1).
* ``uci_gas``    : UCI Gas Sensor Array Drift dataset for naturally varying
                   reliability (Table 4 row 2).
* ``uav_swarm``  : multi-view aerial vehicle classification (Table 4 row 3),
                   served either from the synthetic CIFAR-vehicle pipeline
                   (`train.data_loader`) or from real ProjectAirSim renders
                   (`airsim_integration.collect_multiview`).
"""
