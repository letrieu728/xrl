import pandas as pd
import numpy as np
import networkx as nx

import dice_ml
from dice_ml import Dice

from cxrl.lib.experience import play
from cxrl.lib.causal.infer_network import infer_from_env
from cxrl.lib.utils import convert_and_expand

class DummySklearn:
    """ Class which makes a policy function look like a sklearn model. """

    def __init__(self, pi, n_classes=2):
        """ Constructor for the DummySklearn class.

        --- FIX (Group 2, 2026-11-12): the authors' version hard-coded a
        2-column predict_proba ([[1-a, a]]), which is only valid for
        binary policies (CartPole). For multi-class policies
        (LunarLander, 4 actions) DiCE needs one probability column per
        class. n_classes defaults to 2, so binary behaviour is exactly
        unchanged (one-hot over 2 classes == [[1-a, a]]).
        """
        self.pi = pi
        self.n_classes = int(n_classes)

    def predict_proba(self, X):
        """ Predict probability of action
        (i.e. 1 for the action taken and 0 o.w.)

        Args:
            X: States to "predict" action on.

        Returns:
            One-hot rows with n_classes columns: 1 in the column of the
            action taken, 0 elsewhere.
        """
        X = convert_and_expand(X).astype(float)

        actions = [self.pi(state_v) for state_v in X]
        proba = np.zeros((len(actions), self.n_classes), dtype=float)
        for i, a in enumerate(actions):
            proba[i, int(a)] = 1.0
        return proba
        
    def predict(self, X):
        """ Returns the predicted action for each state. """        
        proba = self.predict_proba(X)
        return(np.nonzero(proba)[1])        
    
        

class XRL:
    """ Class for handling the various components related to xrl. """        
    
    def __init__(self, env, pi, repr_names=None, **kwargs):
        """ Constructor for the XRL class. 

        Args:
            env: OpenAI style environment.
            pi: Policy / function which takes in a 
                state vector and outputs an action.
            repr_names: List of interpretable representations.
        """
        if not callable(pi) and pi is not None:
            raise TypeError("pi is expected to be function.")

        self.env = env
        # --- FIX (Step 3, 2026-11-12): the original code left the next line
        # commented out and stored the bare function as self.pi, so
        # counterfactual()'s self.pi.predict(...) raised AttributeError.
        # DummySklearn (defined above, shipped by the authors) wraps the
        # policy with the sklearn predict/predict_proba API that both
        # __simplify_counterfactuals and DiCE require.
        # --- FIX (Group 2, 2026-11-12): pass the action-space size so
        # DummySklearn returns one probability column per class
        # (binary default preserved when the space is not Discrete).
        _n_classes = getattr(getattr(env, "action_space", None), "n", 2)
        self.pi = DummySklearn(pi, n_classes=_n_classes)

        # infer the causal network form the environment
        self.causalG, self.scm, self.replay_buffer = infer_from_env(self.env, pi=pi, repr_names=repr_names, **kwargs)

        # --- FIX (Step 3, 2026-11-12): counterfactual() also used
        # self.exp and self.state_features, which __init__ never assigned
        # (AttributeError on every call). Build both from the replay
        # buffer returned by infer_from_env, using the dice-ml 0.7.2 API
        # pinned in cxrl/requirements.txt (verified against the installed
        # wheel: Data(dataframe, continuous_features, outcome_name),
        # Model(model, backend='sklearn'), Dice(data, model, method)).
        self.state_features, self.exp = self._build_dice_explainer(repr_names)

    def _build_dice_explainer(self, repr_names):
        """Build the DiCE explainer for counterfactual() from replay data.

        Returns (state_features, explainer). State features are all replay
        columns except the trailing action column; the action column is
        the DiCE outcome. If repr_names was not given, fall back to
        state_0..state_{n-1} + 'action' (infer_DBN's own default is
        integer names, which DiCE cannot use as feature names).
        """
        states, actions, _rewards, _states_new = self.replay_buffer
        states = convert_and_expand(states).astype(float)
        actions = convert_and_expand(actions).astype(float).ravel()
        n_states = states.shape[1]
        if repr_names is None:
            names = [f"state_{i}" for i in range(n_states)] + ["action"]
        else:
            names = list(repr_names)
            assert len(names) == n_states + 1, (
                "repr_names must cover states + action: "
                f"got {len(names)}, need {n_states + 1}")
        state_features = names[:-1]
        # NOTE: counterfactual() and its helpers hard-code the outcome
        # column name 'action' (cf_df.drop(['action']), ...). The DiCE
        # dataframe therefore always uses 'action' as its last column,
        # whatever repr_names calls it (the notebook uses 'push'); the
        # causal graph built by infer_DBN still uses repr_names.
        df = pd.DataFrame(
            np.concatenate([states, actions[:, None]], axis=1),
            columns=state_features + ["action"])
        df["action"] = df["action"].astype(int)
        dice_data = dice_ml.Data(
            dataframe=df, continuous_features=state_features,
            outcome_name="action")
        dice_model = dice_ml.Model(model=self.pi, backend="sklearn")
        return state_features, Dice(dice_data, dice_model, method="random")


    def local_causal_network(self, query_state):
        """ Compute the local causal network for the query instance. 

        Args:
            query_state: State vector + action.

        Returns:
            A causal graph.
        """
        if query_state.shape[0] != 1:
            raise ValueError("query_state must be a single instance.")
            
        nstates = query_state.shape[1]
        columns = query_state.columns

        localG = nx.DiGraph()
        
        causes = []
        for i in range(nstates):
            if i not in self.scm:
                continue
            
            local_causes = self.scm[i].local_treatments(query_state)
            for treat in np.nonzero(local_causes[0])[0]:
                localG.add_edge(columns[treat], columns[i])

        return localG
    
        
    def __simplify_counterfactuals(self, cf_df, query_instance, desired_action):
        """ Simplifies the dice counterfactual intstances. 

        Args:
            cf_df: Dice counterfactual dataframe.
            query_instance: State + action.
            desired_action: Counterfactual action.

        Returns:
            Simplified counterfactual dataframe.
        """
        for s in self.state_features:
            smp_cf_df = cf_df.copy()

            # test if changing the state s to query instance changes
            # the expected outcome
            smp_cf_df[s] = query_instance[s].values[0]
            pred = self.pi.predict(smp_cf_df.drop(['action'], axis=1))

            # save the changes where the prediction was the same
            cf_df.loc[pred==desired_action, s] = query_instance[s].values[0]

        return cf_df

    def __dominating_counterfactuals(self, cf_df, query_instance):
        """ Identifies counterfactuals which dominate others w.r.t. proximity. 

        Args:
            cf_df: Counterfactual dataframe.
            query_instance: Actual state.

        Returns:
            Dataframe of dominating counterfactuals.
        """
        # For each cf, identifies which states are different
        diff_cf = cf_df.drop(['action'], axis=1) == query_instance.values[0]
        
        dom = set([])
        # Group cf's by altered states
        for k, v in diff_cf.groupby(diff_cf.columns.tolist()):
            # column indices which have different states
            diff_index = np.nonzero(np.array(k)==False)[0]  
    
            # columns with different states
            cols = diff_cf.columns[diff_index]            
            cf_vals = cf_df.loc[v.index, cols]

            # center around the query instance state values
            cf_difference = cf_vals[cols] - query_instance[cols].values[0]
            cf_difference = cf_difference.drop_duplicates()

            # Group by those less than / greater than query instance
            for k1, v1 in (cf_difference < 0).groupby(cols.tolist()):
                # --- FIX (Step 3, 2026-11-12): with >=2 differing columns,
                # groupby yields k1 as a TUPLE of bools; the original code
                # wrapped it as [tuple], and Index[[tuple]] raises
                # IndexError on pandas 2.x. Normalize tuple->list so the
                # next line gets a proper boolean mask (single-column
                # groups still yield a scalar, kept as [scalar]).
                if isinstance(k1, tuple):
                    k1 = list(k1)
                elif not isinstance(k1, list):
                    k1 = [k1]

                # cf states less than query
                lesser_cols = cf_difference.columns[k1]  

                # cf states greater than query
                greater_cols = [c for c in cf_difference.columns if c not in lesser_cols] 
            
                # get the dominated rows
                cf_lesser = cf_difference[lesser_cols]
                cf_greater = cf_difference[greater_cols]
                
                index = cf_difference.index

                # cfs closest to query instance from below
                dom_bel = index[(cf_lesser.values[:, None] <= cf_lesser.values) \
                                .all(axis=2).sum(axis=1) == 1]

                # cfs closest to query instance from above
                dom_abv = index[(cf_greater.values[:, None] >= cf_greater.values) \
                                .all(axis=2).sum(axis=1) == 1]
        
                dom = dom | set(dom_bel) | set(dom_abv)

        # --- FIX (Step 3, 2026-11-12): pandas >=1.5 forbids a set as a
        # .loc indexer ("Passing a set as an indexer is not supported").
        # Sort the collected index labels: same rows, deterministic order.
        return cf_df.loc[sorted(dom)]

    
    def counterfactual(self, query_instance, desired_action, return_score=True):
        """ Generates a list of counterfactuals for the state / action. 

        Args:
            query_instance: State vector.
            desired_action: Counterfactual action.
            return_score: Returns a local feature importance score.
            
        Returns:
            List of counterfactuals.
        """
        if 'action' in query_instance.columns:
            # desired action should not equal the observed action
            assert (desired_action != query_instance['action']).all(), \
                "desired_action must be counterfactual"
            query_instance = query_instance.drop(['action'], axis=1)

            assert query_instance.shape[0] == 1, "Expected a single instance"
            
        e1 = self.exp.generate_counterfactuals(query_instance, total_CFs=40, desired_range=None,
                                  desired_class=desired_action, posthoc_sparsity_param=None,
                                  permitted_range=None, features_to_vary="all")
        cf_df = e1.cf_examples_list[0].final_cfs_df.copy()

        cf_df = self.__simplify_counterfactuals(cf_df, query_instance, desired_action)
        cf_df = self.__dominating_counterfactuals(cf_df, query_instance)

        if return_score:
            # Get the percentage of counterfactuals for each state
            diff_sum = (cf_df.drop(['action'], axis=1) != query_instance.values[0]).sum(axis=0)
            score = (diff_sum / diff_sum.sum()).to_dict()
            return cf_df, score
            
        return cf_df
    

    def render_network(self, G):
        """ Renders a graph using networkx tools """        
        pos = nx.spring_layout(G)
        
        y_off = 0.05
        nx.draw(G, pos)
        
        pos_higher = {}
        
        for k, v in pos.items():
            pos_higher[k] = (v[0], v[1]+y_off)
            
        nx.draw_networkx_labels(G, pos_higher, {k: k for k in pos})

        
    def render_causal_network(self):
        """ Renders the causal network using networkx tools. """
        self.render_network(self.causalG)

