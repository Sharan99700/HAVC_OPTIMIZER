function result = nsga_optimizer(objFns, lb, ub, nVars, options)
% NSGA_OPTIMIZER  Non-dominated Sorting Genetic Algorithm II (NSGA-II)
%                 for multi-objective HVAC optimisation
%
% Minimises TWO objectives simultaneously:
%   obj1 = energy cost proxy  (minimise)
%   obj2 = thermal discomfort (minimise)
%
% Syntax:
%   result = nsga_optimizer(objFns, lb, ub, nVars, options)
%
% Inputs:
%   objFns  - cell array of function handles {@f1, @f2}; each returns scalar
%   lb      - 1×nVars lower bounds
%   ub      - 1×nVars upper bounds
%   nVars   - number of decision variables
%   options - struct:
%               .popSize      (default 80)
%               .maxGen       (default 100)
%               .crossRate    (default 0.9)
%               .mutRate      (default 1/nVars)
%               .eta_c        (default 20)   SBX distribution index
%               .eta_m        (default 20)   polynomial mutation index
%
% Outputs (struct):
%   result.pareto_front     - nPF × nVars  non-dominated decision vectors
%   result.pareto_obj       - nPF × 2      corresponding objective values
%   result.best_position    - 1×nVars  solution closest to utopia point
%   result.best_fitness     - scalar   combined fitness of best solution
%   result.convergence      - 1×maxGen hypervolume-proxy convergence curve
%   result.iterations       - maxGen

% ── defaults ─────────────────────────────────────────────────────────────────
if nargin < 5 || isempty(options), options = struct(); end
popSize   = getOpt(options,'popSize',   80);
maxGen    = getOpt(options,'maxGen',    100);
crossRate = getOpt(options,'crossRate', 0.9);
mutRate   = getOpt(options,'mutRate',   1/nVars);
eta_c     = getOpt(options,'eta_c',     20);
eta_m     = getOpt(options,'eta_m',     20);
nObj      = numel(objFns);

rng(42);

% ── initialise population ─────────────────────────────────────────────────────
pop  = rand(popSize, nVars) .* (ub - lb) + lb;
fits = evalPop(pop, objFns, popSize, nObj);

convergence = zeros(1, maxGen);

% ── main generation loop ──────────────────────────────────────────────────────
for gen = 1:maxGen

    % ── tournament selection → offspring ─────────────────────────────────
    offspring = zeros(popSize, nVars);
    for k = 1:2:popSize
        p1 = tournamentSelect(pop, fits, popSize);
        p2 = tournamentSelect(pop, fits, popSize);
        [c1, c2] = sbxCrossover(p1, p2, lb, ub, crossRate, eta_c);
        c1 = polyMutate(c1, lb, ub, mutRate, eta_m);
        c2 = polyMutate(c2, lb, ub, mutRate, eta_m);
        offspring(k,   :) = c1;
        offspring(min(k+1,popSize),:) = c2;
    end

    offFits = evalPop(offspring, objFns, popSize, nObj);

    % ── combine parent + offspring (μ + λ) ───────────────────────────────
    combined     = [pop;      offspring];
    combinedFits = [fits;     offFits];

    % ── non-dominated sort ────────────────────────────────────────────────
    fronts = nonDomSort(combinedFits);

    % ── fill next generation ──────────────────────────────────────────────
    newPop  = zeros(popSize, nVars);
    newFits = zeros(popSize, nObj);
    count   = 0;

    for f = 1:numel(fronts)
        front = fronts{f};
        cd    = crowdingDistance(combinedFits(front, :));

        if count + numel(front) <= popSize
            newPop(count+1:count+numel(front),   :) = combined(front, :);
            newFits(count+1:count+numel(front),  :) = combinedFits(front, :);
            count = count + numel(front);
        else
            need = popSize - count;
            [~, ord] = sort(cd, 'descend');
            sel = front(ord(1:need));
            newPop(count+1:end, :)  = combined(sel, :);
            newFits(count+1:end, :) = combinedFits(sel, :);
            count = popSize;
            break;
        end
        if count >= popSize, break; end
    end

    pop  = newPop;
    fits = newFits;

    % ── convergence proxy: mean of front-1 objective norms ───────────────
    front1Fits = fits(fronts{1}(fronts{1} <= popSize), :);
    if ~isempty(front1Fits)
        convergence(gen) = mean(vecnorm(front1Fits, 2, 2));
    else
        convergence(gen) = convergence(max(gen-1,1));
    end
end

% ── extract Pareto front ──────────────────────────────────────────────────────
pfIdx        = fronts{1}(fronts{1} <= popSize);
pareto_front = pop(pfIdx, :);
pareto_obj   = fits(pfIdx, :);

% ── best solution: closest to normalised utopia [0,0] ────────────────────────
mn   = min(pareto_obj);
mx   = max(pareto_obj);
rng_ = mx - mn;
rng_(rng_ == 0) = 1;
normObj = (pareto_obj - mn) ./ rng_;
dist    = vecnorm(normObj, 2, 2);
[bFit, bIdx] = min(dist);

result.pareto_front  = pareto_front;
result.pareto_obj    = pareto_obj;
result.best_position = pareto_front(bIdx, :);
result.best_fitness  = bFit;
result.convergence   = convergence;
result.iterations    = maxGen;

end

% ═══════════════════════════════════════════════════════════════════════════════
%  LOCAL HELPERS
% ═══════════════════════════════════════════════════════════════════════════════

function fits = evalPop(pop, objFns, n, nObj)
    fits = zeros(n, nObj);
    for i = 1:n
        for j = 1:nObj
            fits(i,j) = objFns{j}(pop(i,:));
        end
    end
end

function fronts = nonDomSort(fits)
% Returns cell array of index vectors, sorted by dominance rank
    n = size(fits,1);
    domCount  = zeros(n,1);    % # solutions that dominate solution i
    dominated = cell(n,1);     % set dominated by solution i

    for i = 1:n
        for j = 1:n
            if i==j, continue; end
            if dominates(fits(i,:), fits(j,:))
                dominated{i}(end+1) = j;
            elseif dominates(fits(j,:), fits(i,:))
                domCount(i) = domCount(i)+1;
            end
        end
    end

    fronts  = {};
    current = find(domCount==0)';
    while ~isempty(current)
        fronts{end+1} = current; %#ok<AGROW>
        next = [];
        for i = current
            for j = dominated{i}
                domCount(j) = domCount(j)-1;
                if domCount(j)==0, next(end+1) = j; end %#ok<AGROW>
            end
        end
        current = next;
    end
end

function flag = dominates(a, b)
% a dominates b if a ≤ b in all objectives and < in at least one
    flag = all(a <= b) && any(a < b);
end

function cd = crowdingDistance(fits)
    n    = size(fits,1);
    nObj = size(fits,2);
    cd   = zeros(n,1);
    for m = 1:nObj
        [~, ord] = sort(fits(:,m));
        cd(ord(1))   = inf;
        cd(ord(end)) = inf;
        rng_ = fits(ord(end),m) - fits(ord(1),m);
        if rng_ == 0, continue; end
        for k = 2:n-1
            cd(ord(k)) = cd(ord(k)) + (fits(ord(k+1),m) - fits(ord(k-1),m)) / rng_;
        end
    end
end

function winner = tournamentSelect(pop, fits, n)
% Binary tournament on crowding-distance-augmented rank (simplified: use front-1 fitness norm)
    i = randi(n);
    j = randi(n);
    if norm(fits(i,:)) <= norm(fits(j,:))
        winner = pop(i,:);
    else
        winner = pop(j,:);
    end
end

function [c1, c2] = sbxCrossover(p1, p2, lb, ub, crossRate, eta)
% Simulated Binary Crossover
    n  = numel(p1);
    c1 = p1; c2 = p2;
    if rand < crossRate
        for k = 1:n
            if abs(p1(k)-p2(k)) < 1e-10, continue; end
            u  = rand;
            if u <= 0.5
                beta = (2*u)^(1/(eta+1));
            else
                beta = (1/(2*(1-u)))^(1/(eta+1));
            end
            c1(k) = 0.5*(( 1+beta)*p1(k) + (1-beta)*p2(k));
            c2(k) = 0.5*(( 1-beta)*p1(k) + (1+beta)*p2(k));
            c1(k) = max(lb(k), min(ub(k), c1(k)));
            c2(k) = max(lb(k), min(ub(k), c2(k)));
        end
    end
end

function x = polyMutate(x, lb, ub, mutRate, eta)
% Polynomial Mutation
    n = numel(x);
    for k = 1:n
        if rand < mutRate
            delta = min(x(k)-lb(k), ub(k)-x(k)) / (ub(k)-lb(k));
            u = rand;
            if u < 0.5
                deltaq = (2*u + (1-2*u)*(1-delta)^(eta+1))^(1/(eta+1)) - 1;
            else
                deltaq = 1 - (2*(1-u) + 2*(u-0.5)*(1-delta)^(eta+1))^(1/(eta+1));
            end
            x(k) = x(k) + deltaq*(ub(k)-lb(k));
            x(k) = max(lb(k), min(ub(k), x(k)));
        end
    end
end

function v = getOpt(s, field, default)
    if isfield(s, field) && ~isempty(s.(field))
        v = s.(field);
    else
        v = default;
    end
end