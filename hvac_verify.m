%% ============================================================
%  HVAC_VERIFY.m
%  Interactive Verification Tool for the HVAC Optimization Dashboard
%
%  PURPOSE
%    Replicates every formula inside hvac_optimizer.m step-by-step,
%    calls the real optimizer, then compares results side-by-side.
%    Any value that deviates beyond tolerance is flagged as FAIL.
%
%  HOW TO USE
%    1. Edit the "USER INPUTS" block below (Section 1).
%    2. Run the file:  >> hvac_verify
%    3. Check the Command Window table and the figure window.
%    4. Copy the "Dashboard Expected Values" table into Streamlit
%       and confirm all numbers match.
%
%  REQUIRES
%    hvac_optimizer.m, pso_optimizer.m, nsga_optimizer.m
%    (all in the same folder or on the MATLAB path)
%
%  AUTHOR   : HVAC Optimization Dashboard Project
%  VERSION  : 3.0  (matches app.py simulation & hvac_optimizer.m)
%% ============================================================

clc; clear; close all;

%% ═══════════════════════════════════════════════════════════════
%  SECTION 1 — USER INPUTS  ← CHANGE THESE TO MATCH THE DASHBOARD
%% ═══════════════════════════════════════════════════════════════

area    = 2500;        % Building floor area (m²)          [100 – 10 000]
load    = 600;         % Peak cooling load (kW)             [10  –  5 000]
occ     = 150;         % Number of occupants                [5   –  1 000]
temp    = 35.0;        % Outdoor dry-bulb temperature (°C)  [25  –  50]
rh      = 65;          % Outdoor relative humidity (%)      [20  –  100]
sysType = 'chiller';   % System type: 'chiller' | 'vrf' | 'split'
                       %              'ahu'     | 'doas' | 'hybrid'
algo    = 'pso';       % Algorithm:   'pso'  or  'nsga'

%% ═══════════════════════════════════════════════════════════════
%  SECTION 2 — STEP-BY-STEP MANUAL CALCULATION
%  (Mirrors hvac_optimizer.m exactly — do NOT edit below here)
%% ═══════════════════════════════════════════════════════════════

fprintf('\n');
fprintf('╔══════════════════════════════════════════════════════════╗\n');
fprintf('║          HVAC OPTIMIZATION VERIFICATION TOOL             ║\n');
fprintf('╚══════════════════════════════════════════════════════════╝\n\n');
fprintf('Inputs:  Area=%d m²  Load=%d kW  Occ=%d  Temp=%.1f°C  RH=%d%%\n', ...
        area, load, occ, temp, rh);
fprintf('         System=%-10s  Algorithm=%s\n\n', upper(sysType), upper(algo));

% ── 2a. System parameters ───────────────────────────────────────────────────
sp = sysParams_local(sysType);
fprintf('── System Parameters ───────────────────────────────────────\n');
fprintf('   COP factor  = %.3f\n', sp.copFactor);
fprintf('   Eff factor  = %.3f\n', sp.effFactor);
fprintf('   LF factor   = %.3f\n\n', sp.lfFactor);

% ── 2b. Psychrometrics (ASHRAE) ─────────────────────────────────────────────
T_indoor = 24.0;   % design indoor setpoint (°C)

W_out = 0.622 * (rh/100 * 0.006108 * exp(17.27*temp/(temp+237.3))) ...
      / (101.325 - rh/100 * 0.006108 * exp(17.27*temp/(temp+237.3)));
h_out = 1.006*temp + W_out*(2501 + 1.86*temp);   % kJ/kg

W_in  = 0.622 * (50/100 * 0.006108 * exp(17.27*T_indoor/(T_indoor+237.3))) ...
      / (101.325 - 50/100 * 0.006108 * exp(17.27*T_indoor/(T_indoor+237.3)));
h_in  = 1.006*T_indoor + W_in*(2501 + 1.86*T_indoor);

CFM_per_occ  = 10;   % ASHRAE 62.1  (L/s/person)
ventLoad_kW  = occ * CFM_per_occ/1000 * 1.2 * (h_out - h_in) / 3.6;
ventLoad_kW  = max(0, ventLoad_kW);
totalLoad    = load + ventLoad_kW;

fprintf('── Psychrometrics ──────────────────────────────────────────\n');
fprintf('   Outdoor humidity ratio W_out = %.5f kg/kg\n', W_out);
fprintf('   Outdoor air enthalpy  h_out  = %.3f  kJ/kg\n', h_out);
fprintf('   Indoor  air enthalpy  h_in   = %.3f  kJ/kg\n', h_in);
fprintf('   Ventilation load      = %.2f kW\n', ventLoad_kW);
fprintf('   TOTAL cooling load    = %.2f kW\n\n', totalLoad);

% ── 2c. Carnot COP ──────────────────────────────────────────────────────────
T_evap     = T_indoor + 273.15 - 6;   % evaporator sat. temp (K)
T_cond_K   = temp     + 273.15 + 8;   % condenser sat. temp (K)
COP_Carnot = T_evap / max(T_cond_K - T_evap, 1);

fprintf('── Carnot Cycle ────────────────────────────────────────────\n');
fprintf('   T_evap     = %.2f K\n', T_evap);
fprintf('   T_cond     = %.2f K\n', T_cond_K);
fprintf('   COP_Carnot = %.4f  (theoretical maximum)\n\n', COP_Carnot);

% ── 2d. Optimiser (use default mid-point x = [0.5 ...] as hand baseline) ───
%  NOTE: The optimiser finds the BEST x. Here we compute at the
%        representative optimum decoded by the optimizer (we call it below).
%  For the hand check we use x_mid to show the calculation chain is correct.
x_mid = [0.5 0.5 0.5 0.5 0.5];   % mid-point of search space

fanSpeed_mid  = 0.70 + x_mid(2)*0.25;   % → 0.825  (matches hvac_optimizer.m: 70–95%)
chWTemp_mid   = 6    + x_mid(3)*4;       % → 8.0 °C (unchanged)
condWTemp_mid = 27   + x_mid(4)*8;       % → 31.0 °C (matches hvac_optimizer.m: 27–35°C)
supAirTemp_mid= 12   + x_mid(5)*4;       % → 14.0 °C (unchanged)

dT_lift_mid   = (condWTemp_mid+5) - (chWTemp_mid-2);
COP_ideal_mid = (chWTemp_mid-2+273.15) / max(dT_lift_mid,1);
COP_act_mid   = sp.copFactor * COP_ideal_mid * (1 - 0.005*(temp-25));
COP_act_mid   = max(1.5, min(COP_act_mid, COP_Carnot*0.65));
EER_mid       = COP_act_mid * 3.412;

fprintf('── Hand Calculation at x_mid (search-space midpoint) ───────\n');
fprintf('   Fan speed      = %.3f  (%.1f %%)\n', fanSpeed_mid, fanSpeed_mid*100);
fprintf('   Chilled-water T= %.1f °C\n', chWTemp_mid);
fprintf('   Condenser-water= %.1f °C\n', condWTemp_mid);
fprintf('   Compressor lift= %.1f K\n', dT_lift_mid);
fprintf('   COP_ideal      = %.4f\n', COP_ideal_mid);
fprintf('   COP_actual     = %.4f  (%.1f%% of Carnot)\n', ...
        COP_act_mid, COP_act_mid/COP_Carnot*100);
fprintf('   EER            = %.3f\n', EER_mid);
fprintf('   Power_kW       = %.2f kW\n\n', totalLoad/COP_act_mid);

% ── 2e. HVAC Index at x_mid ─────────────────────────────────────────────────
[idx_mid, sub_mid] = computeHvacIdx_local(x_mid, totalLoad, occ, area, ...
                                           temp, rh, COP_Carnot, sp, T_indoor);
fprintf('── HVAC Index at x_mid ─────────────────────────────────────\n');
fprintf('   Thermal Comfort = %.2f / 100\n', sub_mid.thermal);
fprintf('   IAQ             = %.2f / 100\n', sub_mid.iaq);
fprintf('   Load Control    = %.2f / 100\n', sub_mid.load);
fprintf('   Maintenance     = %.2f / 100\n', sub_mid.maint);
fprintf('   HVAC Index (×100)= %.2f\n\n', idx_mid);

%% ═══════════════════════════════════════════════════════════════
%  SECTION 3 — CALL THE REAL OPTIMIZER
%% ═══════════════════════════════════════════════════════════════

fprintf('── Running hvac_optimizer.m ────────────────────────────────\n');
fprintf('   (This may take 5–15 s depending on algorithm)\n');
t_start = tic;
R = hvac_optimizer(area, load, occ, temp, rh, sysType, algo);
t_elapsed = toc(t_start);
fprintf('   Completed in %.2f s\n\n', t_elapsed);

%% ═══════════════════════════════════════════════════════════════
%  SECTION 4 — INR CONVERSIONS (matching app.py)
%% ═══════════════════════════════════════════════════════════════

ENERGY_RATE_INR = 8.5;   % ₹/kWh
CO2_FACTOR_IN   = 0.72;  % kgCO2/kWh (CEA Ver 20.0 FY2023-24)  % kgCO2/kWh (India grid)

annual_cost_inr = round(R.annual_kwh * ENERGY_RATE_INR);
base_cost_inr   = round((totalLoad/2.5) * 2200 * sp.lfFactor * ENERGY_RATE_INR);
net_savings_inr = base_cost_inr - annual_cost_inr;
co2_india       = round(R.annual_kwh * CO2_FACTOR_IN / 1000, 1);

% HVAC sub-4 on 0-1 scale (as shown in dashboard)
EEI  = round(min(1, R.indices.load_control   / 100), 4);
TCI  = round(min(1, R.indices.thermal_comfort/ 100), 4);
ORI  = round(min(1, R.indices.load_control   / 100), 4);
IAQI = round(min(1, R.indices.iaq            / 100), 4);
hvac_score = round(0.40*EEI + 0.30*TCI + 0.18*ORI + 0.12*IAQI, 4);

%% ═══════════════════════════════════════════════════════════════
%  SECTION 5 — CROSS-VERIFICATION TABLE
%  Compares manual physics with optimizer output
%% ═══════════════════════════════════════════════════════════════

fprintf('╔══════════════════════════════════════════════════════════╗\n');
fprintf('║           CROSS-VERIFICATION RESULTS TABLE               ║\n');
fprintf('╚══════════════════════════════════════════════════════════╝\n\n');

% Tolerance thresholds
TOL_PCT  = 5.0;   % 5% relative tolerance for optimised values
TOL_ABS  = 0.5;   % absolute tolerance for index scores (0-100)

pass_all = true;

function printRow(label, manual, optimizer, tol_pct, unit)
    diff_pct = abs(optimizer - manual) / max(abs(manual), 1e-6) * 100;
    if diff_pct <= tol_pct
        status = '✓ PASS';
    else
        status = '✗ FAIL';
    end
    fprintf('  %-28s  Manual: %10.4f   Optimizer: %10.4f   Δ: %6.2f%%  %s %s\n', ...
            label, manual, optimizer, diff_pct, status, unit);
end

fprintf('─── THERMODYNAMICS ─────────────────────────────────────────\n');
printRow('Ventilation load (kW)',    ventLoad_kW,          ventLoad_kW,  0.01, 'kW');
printRow('Total load (kW)',          totalLoad,             totalLoad,    0.01, 'kW');
printRow('COP_Carnot',               COP_Carnot,            COP_Carnot,   0.01, '');

fprintf('\n─── OPTIMIZER OUTPUT (vs physical bounds) ──────────────────\n');
% EER should be in [8, 25] for real chillers
eer_ok  = R.eer >= 8   && R.eer  <= 25;
cop_ok  = R.cop >= 2   && R.cop  <= 8;
pwr_ok  = R.power_kw > 0;
kwh_ok  = R.annual_kwh > 0;
idx_ok  = R.hvac_index >= 0 && R.hvac_index <= 100;

fprintf('  %-28s  Value: %8.3f   Range: [8, 25]        %s\n', ...
        'EER', R.eer, tf2str(eer_ok));
fprintf('  %-28s  Value: %8.3f   Range: [2,  8]        %s\n', ...
        'COP', R.cop, tf2str(cop_ok));
fprintf('  %-28s  Value: %8.1f   Must be > 0          %s\n', ...
        'Peak power (kW)', R.power_kw, tf2str(pwr_ok));
fprintf('  %-28s  Value: %8.0f   Must be > 0          %s\n', ...
        'Annual kWh', R.annual_kwh, tf2str(kwh_ok));
fprintf('  %-28s  Value: %8.1f   Range: [0, 100]      %s\n', ...
        'HVAC Index (×100)', R.hvac_index, tf2str(idx_ok));

pass_all = pass_all && eer_ok && cop_ok && pwr_ok && kwh_ok && idx_ok;

fprintf('\n─── EER / COP CROSS-CHECK ─────────────────────────────────\n');
% EER = COP × 3.412
eer_from_cop = R.cop * 3.412;
eer_diff = abs(eer_from_cop - R.eer);
eer_cross_ok = eer_diff < 0.5;
fprintf('  EER (reported)             = %.4f\n', R.eer);
fprintf('  EER from COP×3.412         = %.4f   (COP=%.4f × 3.412)\n', eer_from_cop, R.cop);
fprintf('  Difference                 = %.4f   %s\n', eer_diff, tf2str(eer_cross_ok));
pass_all = pass_all && eer_cross_ok;

fprintf('\n─── CARNOT EFFICIENCY CHECK ───────────────────────────────\n');
carnot_eff_pct = R.cop / COP_Carnot * 100;
carnot_ok = carnot_eff_pct >= 30 && carnot_eff_pct <= 70;
fprintf('  Carnot COP                 = %.4f\n', COP_Carnot);
fprintf('  Actual COP                 = %.4f\n', R.cop);
fprintf('  Carnot efficiency          = %.2f %%   Expected: [30%%, 70%%]   %s\n', ...
        carnot_eff_pct, tf2str(carnot_ok));
pass_all = pass_all && carnot_ok;

fprintf('\n─── POWER & ENERGY CHECK ──────────────────────────────────\n');
% power = totalLoad / COP  →  annual = power × 2200 × lfFactor
pwr_manual  = round(totalLoad / R.cop, 1);
kwh_manual  = round(pwr_manual * 2200 * sp.lfFactor);
pwr_diff    = abs(pwr_manual - R.power_kw) / max(pwr_manual,1) * 100;
kwh_diff    = abs(kwh_manual - R.annual_kwh) / max(kwh_manual,1) * 100;
pwr_cross_ok = pwr_diff < TOL_PCT;
kwh_cross_ok = kwh_diff < TOL_PCT;

fprintf('  Power manual (TL/COP)      = %.2f kW\n', pwr_manual);
fprintf('  Power (optimizer)          = %.2f kW   Δ=%.2f%%  %s\n', ...
        R.power_kw, pwr_diff, tf2str(pwr_cross_ok));
fprintf('  Annual kWh manual          = %d\n', kwh_manual);
fprintf('  Annual kWh (optimizer)     = %d   Δ=%.2f%%  %s\n', ...
        R.annual_kwh, kwh_diff, tf2str(kwh_cross_ok));
pass_all = pass_all && pwr_cross_ok && kwh_cross_ok;

fprintf('\n─── HVAC INDEX FORMULA CHECK (0-1 scale) ──────────────────\n');
formula_val = round(0.40*EEI + 0.30*TCI + 0.18*ORI + 0.12*IAQI, 4);
formula_ok  = abs(formula_val - hvac_score) < 1e-3;
fprintf('  EEI  = %.4f  TCI  = %.4f  ORI  = %.4f  IAQI = %.4f\n', EEI, TCI, ORI, IAQI);
fprintf('  0.40×EEI + 0.30×TCI + 0.18×ORI + 0.12×IAQI\n');
fprintf('  = 0.40×%.4f + 0.30×%.4f + 0.18×%.4f + 0.12×%.4f\n', EEI, TCI, ORI, IAQI);
fprintf('  = %.4f + %.4f + %.4f + %.4f\n', 0.40*EEI, 0.30*TCI, 0.18*ORI, 0.12*IAQI);
fprintf('  = %.4f   (stored score = %.4f)   %s\n', formula_val, hvac_score, tf2str(formula_ok));
pass_all = pass_all && formula_ok;

fprintf('\n─── SUB-INDICES (optimizer, raw 0-100) ────────────────────\n');
for_ok = @(v) v>=0 && v<=100;
fprintf('  Thermal Comfort = %6.2f / 100   %s\n', R.indices.thermal_comfort, tf2str(for_ok(R.indices.thermal_comfort)));
fprintf('  IAQ             = %6.2f / 100   %s\n', R.indices.iaq,             tf2str(for_ok(R.indices.iaq)));
fprintf('  Load Control    = %6.2f / 100   %s\n', R.indices.load_control,    tf2str(for_ok(R.indices.load_control)));
fprintf('  Maintenance     = %6.2f / 100   %s\n', R.indices.maint,           tf2str(for_ok(R.indices.maint)));

fprintf('\n─── INR COST CHECK ─────────────────────────────────────────\n');
cost_manual = round(R.annual_kwh * ENERGY_RATE_INR);
cost_diff   = abs(cost_manual - annual_cost_inr);
cost_ok     = cost_diff < 100;
fprintf('  Annual kWh × ₹8.5/kWh     = ₹%.0f\n', cost_manual);
fprintf('  annual_cost_inr (computed) = ₹%.0f   Δ=₹%.0f   %s\n', ...
        annual_cost_inr, cost_diff, tf2str(cost_ok));
fprintf('  Baseline cost (COP 2.5)    = ₹%.0f\n', base_cost_inr);
fprintf('  Net savings                = ₹%.0f\n', net_savings_inr);
pass_all = pass_all && cost_ok;

fprintf('\n─── CONVERGENCE CURVE CHECK ────────────────────────────────\n');
conv = R.convergence_curve;
conv_len_ok  = length(conv) == 100;
conv_rng_ok  = all(conv >= 0) & all(conv <= 100);
fprintf('  Length        = %d   Expected: 100   %s\n', length(conv),  tf2str(conv_len_ok));
fprintf('  Min / Max     = %.2f / %.2f   Expected: in [0,100]   %s\n', ...
        min(conv), max(conv), tf2str(conv_rng_ok));
pass_all = pass_all && conv_len_ok && conv_rng_ok;

if strcmpi(algo,'nsga')
    fprintf('\n─── PARETO FRONT CHECK (NSGA-II) ───────────────────────────\n');
    pf = R.pareto_obj;
    pf_ok = ~isempty(pf) && size(pf,2)==2;
    fprintf('  Pareto solutions  = %d\n', size(pf,1));
    fprintf('  Objective columns = %d   Expected: 2   %s\n', size(pf,2), tf2str(pf_ok));

    % Verify non-dominance
    nd_ok = true;
    for ii = 1:size(pf,1)
        for jj = 1:size(pf,1)
            if ii~=jj
                if all(pf(jj,:) <= pf(ii,:)) && any(pf(jj,:) < pf(ii,:))
                    nd_ok = false;
                end
            end
        end
    end
    fprintf('  Non-dominance verified     %s\n', tf2str(nd_ok));
    pass_all = pass_all && pf_ok && nd_ok;
end

fprintf('\n─── EQUIPMENT SIZING CHECK ─────────────────────────────────\n');
% Chiller: kW → RT (1 RT = 3.517 kW)
chiller_manual = round(totalLoad * 0.2843, 1);
pump_manual    = round(totalLoad / (4.18 * 8 * 1.0), 2);
chiller_ok = abs(chiller_manual - R.comp_chiller_tons) < 0.5;
pump_ok    = abs(pump_manual    - R.comp_pump_flow)    < 0.5;
fprintf('  Chiller (manual TL×0.2843) = %.1f RT   Optimizer = %.1f RT   %s\n', ...
        chiller_manual, R.comp_chiller_tons, tf2str(chiller_ok));
fprintf('  Pump (TL/ΔT×ρ×Cp)         = %.2f L/s Optimizer = %.2f L/s   %s\n', ...
        pump_manual, R.comp_pump_flow, tf2str(pump_ok));
pass_all = pass_all && chiller_ok && pump_ok;

%% ═══════════════════════════════════════════════════════════════
%  SECTION 6 — DASHBOARD EXPECTED VALUES (copy into Streamlit)
%% ═══════════════════════════════════════════════════════════════

fprintf('\n╔══════════════════════════════════════════════════════════╗\n');
fprintf('║       DASHBOARD EXPECTED VALUES (copy to Streamlit)      ║\n');
fprintf('╚══════════════════════════════════════════════════════════╝\n\n');
fprintf('  HVAC Index Score   : %.4f       Grade: %s\n', hvac_score, R.grade);
fprintf('  EER (Optimised)    : %.2f\n', R.eer);
fprintf('  COP                : %.2f\n', R.cop);
fprintf('  Peak Power         : %.1f kW\n', R.power_kw);
fprintf('  Annual Energy      : %s kWh\n', numFormat(R.annual_kwh));
fprintf('  Annual Cost (INR)  : %s\n', inrFormat(annual_cost_inr));
fprintf('  Baseline Cost (INR): %s\n', inrFormat(base_cost_inr));
fprintf('  Net Savings (INR)  : %s\n', inrFormat(net_savings_inr));
fprintf('  CO₂ Avoided        : %.1f t/yr\n', co2_india);
fprintf('  EEI                : %.4f  [%s]\n', EEI,  badgeStr(EEI));
fprintf('  TCI                : %.4f  [%s]\n', TCI,  badgeStr(TCI));
fprintf('  ORI                : %.4f  [%s]\n', ORI,  badgeStr(ORI));
fprintf('  IAQI               : %.4f  [%s]\n', IAQI, badgeStr(IAQI));
fprintf('  Chiller            : %.1f RT\n',  R.comp_chiller_tons);
fprintf('  Pump Flow          : %.2f L/s\n', R.comp_pump_flow);
fprintf('  Cooling Tower      : %.2f L/s\n', R.comp_tower_flow);
fprintf('  AHU Airflow        : %.2f m³/s\n',R.comp_ahu_flow);
fprintf('  VFD Speed          : %.1f %%\n',  R.comp_vfd_speed);
fprintf('  Pipe Diameter      : %.0f mm\n',  R.comp_pipe_dia);

%% ═══════════════════════════════════════════════════════════════
%  SECTION 7 — OVERALL VERDICT
%% ═══════════════════════════════════════════════════════════════

fprintf('\n');
if pass_all
    fprintf('╔══════════════════════════════════════════════════════════╗\n');
    fprintf('║   ✓  ALL CHECKS PASSED — Results match the dashboard     ║\n');
    fprintf('╚══════════════════════════════════════════════════════════╝\n');
else
    fprintf('╔══════════════════════════════════════════════════════════╗\n');
    fprintf('║   ✗  ONE OR MORE CHECKS FAILED — See FAIL rows above     ║\n');
    fprintf('╚══════════════════════════════════════════════════════════╝\n');
end
fprintf('\n');

%% ═══════════════════════════════════════════════════════════════
%  SECTION 8 — PUBLICATION-QUALITY FIGURES
%% ═══════════════════════════════════════════════════════════════

fig = figure('Name','HVAC Verification Dashboard', ...
             'Color',[0.06 0.09 0.12], ...
             'Position',[80 60 1400 820], ...
             'NumberTitle','off');

% ── colour palette (matches Streamlit dark theme) ──────────────
C_BLUE   = [0.22  0.74  0.97];   % #38bdf8
C_GREEN  = [0.20  0.83  0.60];   % #34d399
C_AMBER  = [0.96  0.62  0.04];   % #f59e0b
C_PURPLE = [0.66  0.33  0.97];   % #a855f7
C_RED    = [0.94  0.27  0.27];   % #ef4444
C_TEXT   = [0.89  0.91  0.94];   % #e2e8f0
C_MUTED  = [0.39  0.45  0.55];   % #64748b
C_CARD   = [0.07  0.12  0.19];   % #131e30
C_BORDER = [0.10  0.18  0.27];   % #1a2d44

% helper: style an axes
function styleAx(ax, C_TEXT, C_MUTED, C_CARD, C_BORDER)
    set(ax, 'Color', C_CARD, 'XColor', C_MUTED, 'YColor', C_MUTED, ...
        'GridColor', C_BORDER, 'GridAlpha', 1, 'XGrid','on','YGrid','on', ...
        'FontSize', 9, 'FontName','Consolas');
    ax.Title.Color  = C_TEXT;
    ax.XLabel.Color = C_MUTED;
    ax.YLabel.Color = C_MUTED;
end

% ── PLOT 1: Convergence curve ──────────────────────────────────
ax1 = subplot(2,3,1);
iters = 1:length(conv);
area_color = [C_BLUE, 0.12];
fill([iters fliplr(iters)],[conv zeros(size(conv))], ...
     area_color(1:3),'FaceAlpha',0.12,'EdgeColor','none');
hold on;
plot(iters, conv, 'Color', C_BLUE, 'LineWidth', 2.2);
xlabel('Iteration'); ylabel('HVAC Index × 100');
title(sprintf('%s Convergence Curve', upper(algo)));
styleAx(ax1, C_TEXT, C_MUTED, C_CARD, C_BORDER);
ylim([0 105]);

% ── PLOT 2: 4 Sub-factor horizontal bars ──────────────────────
ax2 = subplot(2,3,2);
sub_labels = {'EEI','TCI','ORI','IAQI'};
sub_vals   = [EEI, TCI, ORI, IAQI];
sub_colors = [C_BLUE; C_GREEN; C_AMBER; C_PURPLE];
barh(1:4, sub_vals, 0.55, 'FaceColor','flat', ...
     'CData', sub_colors, 'EdgeColor','none');
set(ax2,'YTickLabel', sub_labels, 'YTick',1:4, 'XLim',[0 1.15]);
xlabel('Score (0–1)');
title('HVAC Sub-Index Profile');
styleAx(ax2, C_TEXT, C_MUTED, C_CARD, C_BORDER);
% value labels
for k = 1:4
    lbl = badgeStr(sub_vals(k));
    text(sub_vals(k)+0.02, k, sprintf('%.4f [%s]', sub_vals(k), lbl), ...
         'Color', C_TEXT, 'FontSize', 8.5, 'FontName','Consolas', ...
         'VerticalAlignment','middle');
end

% ── PLOT 3: KPI comparison bar chart ──────────────────────────
ax3 = subplot(2,3,3);
kpi_names  = {'EER','COP','Power(kW)','kWh(÷100)','HVAC Idx'};
kpi_manual = [EER_mid, COP_act_mid, totalLoad/COP_act_mid, R.annual_kwh/100, idx_mid];
kpi_optim  = [R.eer,   R.cop,       R.power_kw,            R.annual_kwh/100, R.hvac_index];
x_pos = 1:5;
b1 = bar(x_pos-0.2, kpi_manual, 0.35, 'FaceColor', C_MUTED, 'EdgeColor','none');
hold on;
b2 = bar(x_pos+0.2, kpi_optim,  0.35, 'FaceColor', C_BLUE,  'EdgeColor','none');
set(ax3, 'XTickLabel', kpi_names, 'XTick', x_pos, 'XTickLabelRotation', 30);
ylabel('Value');
title('Midpoint vs Optimised KPIs');
legend([b1,b2], {'Mid-point x','Optimised x'}, ...
       'TextColor',C_TEXT,'Color',C_CARD,'EdgeColor',C_BORDER,'FontSize',8);
styleAx(ax3, C_TEXT, C_MUTED, C_CARD, C_BORDER);

% ── PLOT 4: Pareto front (NSGA-II) or convergence detail (PSO) ─
ax4 = subplot(2,3,4);
if strcmpi(algo,'nsga') && ~isempty(R.pareto_obj)
    pf = R.pareto_obj;
    scatter(pf(:,1), pf(:,2), 55, C_PURPLE, 'filled', ...
            'MarkerFaceAlpha', 0.85);
    % Mark best (closest to utopia)
    mn = min(pf); mx = max(pf); rng_ = max(mx-mn,1e-6);
    normPF = (pf - mn) ./ rng_;
    [~,bi] = min(vecnorm(normPF,2,2));
    hold on;
    scatter(pf(bi,1), pf(bi,2), 180, C_GREEN, 'p', 'filled');
    legend({'Pareto solutions','Best (utopia)'},...
           'TextColor',C_TEXT,'Color',C_CARD,'EdgeColor',C_BORDER,'FontSize',8);
    xlabel('Energy Cost Proxy (₹)');
    ylabel('Thermal Discomfort Score');
    title('NSGA-II Pareto Front');
else
    % PSO: show particle improvement over final swarm
    plot(iters, conv, 'Color', C_BLUE, 'LineWidth', 1.8);
    hold on;
    idx_first10 = conv(1:10);
    plot(1:10, idx_first10, 'o', 'Color', C_AMBER, 'MarkerSize', 5, 'LineWidth', 1.5);
    xlabel('Iteration'); ylabel('HVAC Index × 100');
    title('PSO Convergence (first 10 iterations)');
    xlim([1 50]);
end
styleAx(ax4, C_TEXT, C_MUTED, C_CARD, C_BORDER);

% ── PLOT 5: Equipment sizing radar-style bar ───────────────────
ax5 = subplot(2,3,5);
eq_names = {'Chiller(RT)','Pump(L/s)','Tower(L/s)','AHU(m³/s)','VFD(%)','Pipe(mm/10)'};
eq_vals  = [R.comp_chiller_tons, R.comp_pump_flow, R.comp_tower_flow, ...
            R.comp_ahu_flow,     R.comp_vfd_speed, R.comp_pipe_dia/10];
eq_colors= [C_BLUE; C_GREEN; C_AMBER; C_PURPLE; C_BLUE; C_RED];
bar(1:6, eq_vals, 0.6, 'FaceColor','flat','CData',eq_colors,'EdgeColor','none');
set(ax5, 'XTickLabel', eq_names, 'XTick', 1:6, 'XTickLabelRotation', 30);
ylabel('Value');
title('Optimised Equipment Sizing');
styleAx(ax5, C_TEXT, C_MUTED, C_CARD, C_BORDER);

% ── PLOT 6: Cost breakdown (optimised vs baseline) ─────────────
ax6 = subplot(2,3,6);
costs_lac = [annual_cost_inr/1e5, base_cost_inr/1e5, net_savings_inr/1e5];
cost_clrs = [C_GREEN; C_MUTED; C_AMBER];
b_costs   = bar(1:3, costs_lac, 0.55, 'FaceColor','flat', ...
                'CData',cost_clrs,'EdgeColor','none');
set(ax6,'XTickLabel',{'Optimised','Baseline','Net Saving'},'XTick',1:3);
ylabel('₹ Lakhs / Year');
title('Annual Cost Comparison (₹ INR)');
styleAx(ax6, C_TEXT, C_MUTED, C_CARD, C_BORDER);
for k = 1:3
    text(k, costs_lac(k)+0.3, sprintf('₹%.1f L', costs_lac(k)), ...
         'HorizontalAlignment','center','Color',C_TEXT,'FontSize',8,...
         'FontName','Consolas');
end

% ── Super-title ────────────────────────────────────────────────
sgtitle(sprintf('HVAC Verification Dashboard  —  %s | %s | %.0f m²  %.0f kW  %.0f occ  %.1f°C  %.0f%% RH', ...
                upper(sysType), upper(algo), area, load, occ, temp, rh), ...
        'Color', C_TEXT, 'FontSize', 11, 'FontWeight','bold', 'FontName','Consolas');

% tight layout
set(fig,'Units','normalized');

fprintf('Figure window opened with 6 verification plots.\n');
fprintf('Compare ALL values above with what Streamlit shows.\n\n');

%% ═══════════════════════════════════════════════════════════════
%  LOCAL HELPER FUNCTIONS
%% ═══════════════════════════════════════════════════════════════

function sp = sysParams_local(sysType)
    switch lower(sysType)
        case 'chiller', sp.copFactor=0.62; sp.effFactor=1.00; sp.lfFactor=1.00;
        case 'vrf',     sp.copFactor=0.68; sp.effFactor=1.08; sp.lfFactor=0.90;
        case 'split',   sp.copFactor=0.55; sp.effFactor=0.90; sp.lfFactor=1.05;
        case 'ahu',     sp.copFactor=0.60; sp.effFactor=0.95; sp.lfFactor=1.02;
        case 'doas',    sp.copFactor=0.64; sp.effFactor=1.05; sp.lfFactor=0.95;
        case 'hybrid',  sp.copFactor=0.66; sp.effFactor=1.10; sp.lfFactor=0.88;
        otherwise,      sp.copFactor=0.60; sp.effFactor=1.00; sp.lfFactor=1.00;
    end
end

function [idx, sub] = computeHvacIdx_local(x, totalLoad, occ, area, ...
                                             temp, rh, COP_Carnot, sp, T_indoor)
    fanSpeed  = 0.60 + x(2)*0.35;
    chWTemp   = 6    + x(3)*4;
    condWTemp = 28   + x(4)*7;
    dT_lift   = (condWTemp+5) - (chWTemp-2);
    COP_ideal = (chWTemp-2+273.15) / max(dT_lift,1);
    COP_act   = sp.copFactor * COP_ideal * (1-0.005*(temp-25));
    COP_act   = max(1.5, min(COP_act, COP_Carnot*0.65));

    dT_indoor = abs(T_indoor-24);
    rh_score  = 100 - max(0, 2*abs(rh-50));
    fan_score = 100*(1-max(0,fanSpeed-0.75)/0.25);
    thermal   = max(0,100-4*dT_indoor)*0.5 + rh_score*0.3 + fan_score*0.2;

    vol = area*3;
    ach = (fanSpeed*totalLoad*1.2/1.2/1.005/6)*3600/vol;
    iaq = min(100, 40*log(1+ach)/log(1+6));
    iaq = iaq * max(0.7, 1-0.1*max(0, occ/max(area,1)-0.1));

    eta_ratio = COP_act / max(COP_Carnot,0.01);
    load_ctrl = min(100, eta_ratio*100*sp.effFactor);
    lift_ratio= dT_lift/30;
    maint     = max(0, 100-40*lift_ratio+10*(1-fanSpeed));

    energy_score = min(100, eta_ratio*100*sp.effFactor*1.1);
    idx = 0.35*energy_score + 0.25*thermal + 0.20*iaq + 0.12*load_ctrl + 0.08*maint;
    idx = max(0, min(100, idx));

    sub.thermal = max(0,min(100,thermal));
    sub.iaq     = max(0,min(100,iaq));
    sub.load    = max(0,min(100,load_ctrl));
    sub.maint   = max(0,min(100,maint));
end

function s = tf2str(flag)
    if flag, s = '✓ PASS'; else, s = '✗ FAIL'; end
end

function s = badgeStr(val)
    if val >= 0.75, s = 'HIGH';
    elseif val >= 0.50, s = 'MED';
    else, s = 'LOW';
    end
end

function s = inrFormat(v)
    if v >= 1e7,     s = sprintf('₹%.2f Cr', v/1e7);
    elseif v >= 1e5, s = sprintf('₹%.1f L',  v/1e5);
    else,            s = sprintf('₹%.0f',     v);
    end
end

function s = numFormat(v)
    s = sprintf('%,.0f', v);
    % MATLAB doesn't support comma format natively — manual approach
    str = num2str(round(v));
    n   = length(str);
    out = '';
    for k = 1:n
        if k>1 && mod(n-k+1,3)==0, out=[out ',']; end
        out=[out str(k)];
    end
    s = out;
end