@torch.no_grad()
def eagle_generate(
    self,
    input_ids: torch.Tensor,
    inputs_embeds: Optional[torch.Tensor] = None,
    temperature: float = 0.0,
    top_p: float = 0.0,
    top_k: float = 0.0,
    max_new_tokens: int = 512,
    max_length: int = 2048,
    log: bool = False,
    is_llama3: bool = False,
    is_cosyvoice3: bool = False,
    early_stop_smooth_type: str = "ewma",
) -> Union[torch.Tensor, Tuple[torch.Tensor, int, int, List[int]]]:
    """Generate text using EAGLE speculative decoding"""
    config = GenerationConfig(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        max_length=max_length,
        log=log,
        is_llama3=is_llama3,
    )

    state = self.generation_manager.prepare_generation(self, input_ids, config)
    padding = self.generation_manager.get_padding_token(input_ids.device)

    # Prefill phase
    draft_tokens, retrieve_indices, tree_mask, tree_position_ids, logits, captured_prefill_aux, _ = (
        initialize_tree(
            input_ids,
            inputs_embeds,
            self,
            state.past_key_values,
            state.logits_processor,
        )
    )

    _verified_collector.prefill(input_ids, captured_prefill_aux, logits)

    accept_length_list = []
    max_decode_steps = config.max_length - self.eagle_layer.total_tokens - 10

    if early_stop_smooth_type == "ewma":
        predict_class = EWMAScorePredictor
        kwargs = {"alpha": 0.1}
    elif early_stop_smooth_type == "momentum":
        predict_class = MomentumScorePredictor
        kwargs = {"window_size": 10}
    else:
        predict_class = MeanScorePredictor
        kwargs = {"window_size": 10}

    predictors = []
    if self.early_stop_method is not None:
        for _ in range(self.early_stop_method.count("_") + 1):
            predictors.append(predict_class(**kwargs))
    is_thinking = True

    for step in range(max_decode_steps):  # noqa: B007
        # Ensure tensors are on correct device
        draft_tokens = draft_tokens.to(input_ids.device)
        tree_position_ids = tree_position_ids.to(input_ids.device)

        if is_cosyvoice3:
            self.base_model.model.llm.llm.model.model.tree_mask = tree_mask
        else:
            self.base_model.model.tree_mask = tree_mask

        # Target model forward pass
        logits, hidden_state_new, _ = tree_decoding(
            self,
            draft_tokens,
            state.past_key_values,
            tree_position_ids,
            state.input_ids,
            retrieve_indices,
        )

        draft_tokens = torch.cat((draft_tokens, padding), dim=1)
        candidates = draft_tokens[0, retrieve_indices]

        # Verification phase
        best_candidate, accept_length, sample_token = evaluate_posterior(
            logits, candidates, state.logits_processor
        )

        new_token_ids = candidates[None, best_candidate, : accept_length + 1].view(-1).tolist()
        if is_thinking and self.tokenizer.stop_think_id in new_token_ids:
            is_thinking = False
        if is_thinking and self.early_stop_method:
            can_stop = False
            for split_pos in range(len(new_token_ids)):
                if new_token_ids[split_pos] in self.tokenizer.step_split_ids:
                    can_stop = True
                    break
            if can_stop:
                scores = []
                for p, m in zip(predictors, self.early_stop_method.split("_")):
                    score = p.predict_next_score()
                    scores.append(score)
                    if m == "confidence":
                        can_stop = can_stop and score and score > 0.8
                    elif m == "progress":
                        can_stop = can_stop and score and score > 0.3
                    elif m == "remain":
                        can_stop = can_stop and score and score < 200
                if early_stop_smooth_type == "paragraph_mean":
                    for p in predictors:
                        p.clear_before()
            if can_stop:
                accept_length = split_pos
                sample_token[..., -1] = self.tokenizer.stop_think_id
                is_thinking = False
                print(f"Early Stop: scores={scores}")

        accept_length_list.append(
            accept_length.item() if torch.is_tensor(accept_length) else accept_length
        )

        _verified_collector.commit(
            candidates[best_candidate, : accept_length_list[-1] + 1],
            hidden_state_new[:, retrieve_indices[best_candidate, : accept_length_list[-1] + 1]],
            logits[best_candidate, : accept_length_list[-1] + 1],
            step=int(step), accepted_extension=accept_length_list[-1],
            token_values=new_token_ids[: accept_length_list[-1] + 1],
            raw_indices=retrieve_indices[best_candidate, : accept_length_list[-1] + 1],
        )

        # Update inference inputs
        (
            state.input_ids,
            inputs_embeds,
            draft_tokens,
            retrieve_indices,
            tree_mask,
            tree_position_ids,
            state.new_token,
            early_stop_signal,
        ) = update_inference_inputs(
            input_ids=state.input_ids,
            inputs_embeds=inputs_embeds,
            candidates=candidates,
            best_candidate=best_candidate,
            accept_length=accept_length,
            retrieve_indices=retrieve_indices,
            logits_processor=state.logits_processor,
            new_token=state.new_token,
            past_key_values_data_list=self.past_key_values_data,
            current_length_data=self.current_length_data,
            model=self,
            hidden_state_new=hidden_state_new,
            sample_token=sample_token,
        )
        if is_thinking and early_stop_signal is not None:
            early_stop_signal_cpu = early_stop_signal.tolist()
            for p, s in zip(predictors, early_stop_signal_cpu):
                p.add_score(s)

        if self.generation_manager.should_stop(
            state.input_ids,
            state.input_len,
            state.new_token,
            config,
            state.stop_token_id,
        ):
            break

    return (
        (state.input_ids, state.new_token, step, accept_length_list)
        if log
        else state.input_ids
    )
