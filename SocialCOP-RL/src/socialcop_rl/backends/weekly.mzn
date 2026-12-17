% Weekly allocation in solver slot order. Inputs use one-based indices.
include "alldifferent.mzn";
int: n_agents;
int: desk_count;
int: max_wfh_days;
set of int: Agents = 1..n_agents;
set of int: Days = 1..5;
array[Agents] of 0..5: requested_days;
array[Agents] of set of Days: wanted_days;
array[Agents] of bool: wanted_breaks;
array[Agents] of set of Agents: desired_partners;
array[Agents, Days] of var opt 1..desk_count: assigned;
array[Agents] of var 0..5: got_table;
array[Agents] of var 0..(11 + n_agents): utilities;

constraint forall(d in Days)(alldifferent([assigned[a,d] | a in Agents]));
constraint forall(a in Agents)(
    got_table[a] = sum(d in Days)(bool2int(occurs(assigned[a,d]))) /\
    got_table[a] >= 5 - max_wfh_days /\
    utilities[a] = 11 + n_agents
        - sum(d in wanted_days[a])(bool2int(absent(assigned[a,d])))
        - abs(got_table[a] - requested_days[a])
        - bool2int(wanted_breaks[a] /\ exists(d in 1..4)(
            occurs(assigned[a,d]) /\ occurs(assigned[a,d+1])))
        - sum(b in desired_partners[a])(bool2int(not exists(d in Days)(
            occurs(assigned[a,d]) /\ occurs(assigned[b,d]))))
);
