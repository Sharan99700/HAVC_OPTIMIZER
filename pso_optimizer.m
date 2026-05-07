function result = pso_optimizer(fitnessFn, lb, ub, nVars, options)
% PSO_OPTIMIZER  Particle Swarm Optimisation for HVAC parameter tuning
%
% Syntax:
%   result = pso_optimizer(fitnessFn, lb, ub, nVars, options)
%
% Inputs:
%   fitnessFn  - function handle  @(x) scalar fitness (lower = better)
%   lb         - 1×nVars lower bounds
%   ub         - 1×nVars upper bounds
%   nVars      - number of decision variables
%   options    - struct with fields:
%                  .nParticles (default 40)
%                  .maxIter    (default 100)
%                  .w          (default 0.729)   inertia weight
%                  .c1         (default 1.494)   cognitive coeff
%                  .c2         (default 1.494)   social coeff
%                  .wDamp      (default 0.99)    inertia damping
%
% Outputs (struct):
%   result.best_position   - 1×nVars optimal decision vector
%   result.best_fitness    - scalar global best fitness value
%   result.convergence     - 1×maxIter convergence curve (best fitness / iter)
%   result.all_positions   - nParticles × nVars final swarm positions
%   result.iterations      - actual number of iterations executed
%   result.improvement     - % improvement from iter-1 to last iter

% ── defaults ────────────────────────────────────────────────────────────────
if nargin < 5 || isempty(options), options = struct(); end
nP    = getOpt(options, 'nParticles', 40);
maxIt = getOpt(options, 'maxIter',    100);
w     = getOpt(options, 'w',          0.729);
c1    = getOpt(options, 'c1',         1.4944);
c2    = getOpt(options, 'c2',         1.4944);
wDamp = getOpt(options, 'wDamp',      0.99);

% ── initialise particles ─────────────────────────────────────────────────────
rng(42);                              % reproducible
pos = rand(nP, nVars) .* (ub - lb) + lb;   % positions
vel = zeros(nP, nVars);                      % velocities

pBestPos = pos;                              % personal best positions
pBestFit = inf(nP, 1);                       % personal best fitness

gBestFit  = inf;                             % global best fitness
gBestPos  = zeros(1, nVars);                 % global best position

convergence = zeros(1, maxIt);

% ── evaluate initial population ──────────────────────────────────────────────
for i = 1:nP
    f = fitnessFn(pos(i, :));
    pBestFit(i) = f;
    if f < gBestFit
        gBestFit = f;
        gBestPos = pos(i, :);
    end
end

% ── main PSO loop ─────────────────────────────────────────────────────────────
for iter = 1:maxIt

    for i = 1:nP
        r1 = rand(1, nVars);
        r2 = rand(1, nVars);

        % ── velocity update (standard PSO) ───────────────────────────────
        vel(i,:) = w * vel(i,:) ...
                 + c1 .* r1 .* (pBestPos(i,:) - pos(i,:)) ...
                 + c2 .* r2 .* (gBestPos       - pos(i,:));

        % ── clamp velocity to ±20 % of search range ──────────────────────
        vMax = 0.20 * (ub - lb);
        vel(i,:) = max(-vMax, min(vMax, vel(i,:)));

        % ── position update ───────────────────────────────────────────────
        pos(i,:) = pos(i,:) + vel(i,:);
        pos(i,:) = max(lb, min(ub, pos(i,:)));   % boundary clamp

        % ── evaluate ──────────────────────────────────────────────────────
        f = fitnessFn(pos(i,:));

        % ── personal best update ──────────────────────────────────────────
        if f < pBestFit(i)
            pBestFit(i)  = f;
            pBestPos(i,:) = pos(i,:);
        end

        % ── global best update ────────────────────────────────────────────
        if f < gBestFit
            gBestFit = f;
            gBestPos = pos(i,:);
        end
    end

    % ── inertia weight damping ───────────────────────────────────────────
    w = w * wDamp;

    convergence(iter) = gBestFit;
end

% ── package results ──────────────────────────────────────────────────────────
firstFit = convergence(1);
lastFit  = convergence(end);
if firstFit ~= 0
    improvement = (firstFit - lastFit) / abs(firstFit) * 100;
else
    improvement = 0;
end

result.best_position = gBestPos;
result.best_fitness  = gBestFit;
result.convergence   = convergence;
result.all_positions = pos;
result.iterations    = maxIt;
result.improvement   = improvement;

end

% ── helper ───────────────────────────────────────────────────────────────────
function v = getOpt(s, field, default)
    if isfield(s, field) && ~isempty(s.(field))
        v = s.(field);
    else
        v = default;
    end
end