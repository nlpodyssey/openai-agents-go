// Copyright 2025 The NLP Odyssey Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package agents

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/nlpodyssey/openai-agents-go/modelsettings"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenAIResponsesModel_FunctionToolOutputWithImage(t *testing.T) {
	const imageURL = "https://example.com/history.png"
	const toolCall = `{"id":"resp_1","output":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"load_history","arguments":"{}"}]}`
	const finalMessage = `{"id":"resp_2","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"summary"}]}]}`
	type requestBody struct {
		Input []struct {
			Type   string          `json:"type"`
			CallID string          `json:"call_id"`
			Output json.RawMessage `json:"output"`
		} `json:"input"`
	}
	var requests []requestBody
	client := NewOpenaiClient(param.Opt[string]{}, param.NewOpt("test-key"),
		option.WithMiddleware(func(req *http.Request, _ option.MiddlewareNext) (*http.Response, error) {
			var body requestBody
			require.NoError(t, json.NewDecoder(req.Body).Decode(&body))
			requests = append(requests, body)
			response := finalMessage
			if len(requests) == 1 {
				response = toolCall
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(response)),
			}, nil
		}),
	)
	tool := NewFunctionTool("load_history", "Load text and an image", func(context.Context, struct{}) (responses.ResponseFunctionCallOutputItemListParam, error) {
		return responses.ResponseFunctionCallOutputItemListParam{
			responses.ResponseFunctionCallOutputItemParamOfInputText("Previous message"),
			{OfInputImage: &responses.ResponseInputImageContentParam{ImageURL: param.NewOpt(imageURL)}},
		}, nil
	})
	agent := New("assistant").WithModelInstance(NewOpenAIResponsesModel("test-model", client)).WithTools(tool)
	runner := Runner{Config: RunConfig{TracingDisabled: true}}
	result, err := runner.Run(t.Context(), agent, "Summarize the history")
	require.NoError(t, err)
	assert.Equal(t, "summary", result.FinalOutput)
	require.Len(t, requests, 2)
	inputs := requests[1].Input
	require.NotEmpty(t, inputs)
	toolOutput := inputs[len(inputs)-1]
	assert.Equal(t, "function_call_output", toolOutput.Type)
	assert.Equal(t, "call_1", toolOutput.CallID)
	assert.JSONEq(t, `[{"type":"input_text","text":"Previous message"},{"type":"input_image","image_url":"https://example.com/history.png"}]`, string(toolOutput.Output))
}

func TestOpenAIResponsesModel_prepareRequest(t *testing.T) {
	t.Run("with ModelSettings.CustomizeResponsesRequest nil", func(t *testing.T) {
		m := NewOpenAIResponsesModel("model-name", NewOpenaiClient(param.Opt[string]{}, param.Opt[string]{}))
		params, opts, err := m.prepareRequest(
			t.Context(),
			param.Opt[string]{},
			InputString("input"),
			modelsettings.ModelSettings{
				CustomizeResponsesRequest: nil,
			},
			nil,
			nil,
			nil,
			"",
			false,
			responses.ResponsePromptParam{},
		)
		require.NoError(t, err)
		assert.Equal(t, &responses.ResponseNewParams{
			Input: responses.ResponseNewParamsInputUnion{
				OfInputItemList: responses.ResponseInputParam{{
					OfMessage: &responses.EasyInputMessageParam{
						Content: responses.EasyInputMessageContentUnionParam{
							OfString: param.NewOpt("input"),
						},
						Role: responses.EasyInputMessageRoleUser,
						Type: responses.EasyInputMessageTypeMessage,
					},
				}},
			},
			Model: "model-name",
		}, params)
		assert.Nil(t, opts)
	})

	t.Run("with typed explicit prompt cache fields", func(t *testing.T) {
		m := NewOpenAIResponsesModel("model-name", NewOpenaiClient(param.Opt[string]{}, param.Opt[string]{}))
		params, _, err := m.prepareRequest(
			t.Context(), param.Opt[string]{}, InputString("boundary"),
			modelsettings.ModelSettings{CustomizeResponsesRequest: func(
				_ context.Context,
				params *responses.ResponseNewParams,
				opts []option.RequestOption,
			) (*responses.ResponseNewParams, []option.RequestOption, error) {
				message := params.Input.OfInputItemList[0].OfMessage
				message.Content = responses.EasyInputMessageContentUnionParam{
					OfInputItemContentList: responses.ResponseInputMessageContentListParam{{
						OfInputText: &responses.ResponseInputTextParam{
							Text:                  "boundary",
							PromptCacheBreakpoint: responses.NewResponseInputTextPromptCacheBreakpointParam(),
						},
					}},
				}
				params.PromptCacheKey = param.NewOpt("cache-key")
				params.PromptCacheOptions = responses.ResponseNewParamsPromptCacheOptions{
					Mode: "explicit", Ttl: "30m",
				}
				return params, opts, nil
			}}, nil, nil, nil, "", false, responses.ResponsePromptParam{},
		)
		require.NoError(t, err)
		encoded, err := json.Marshal(params)
		require.NoError(t, err)
		wire := string(encoded)
		assert.True(t, strings.Contains(wire, `"prompt_cache_key":"cache-key"`), wire)
		assert.True(t, strings.Contains(wire, `"prompt_cache_options":{"mode":"explicit","ttl":"30m"}`), wire)
		assert.True(t, strings.Contains(wire, `"prompt_cache_breakpoint":{"mode":"explicit"}`), wire)
	})

	t.Run("with ModelSettings.CustomizeResponsesRequest returning values", func(t *testing.T) {
		customParams := &responses.ResponseNewParams{
			Model: "foo",
		}
		customOpts := []option.RequestOption{
			option.WithHeader("bar", "baz"),
		}

		m := NewOpenAIResponsesModel("model-name", NewOpenaiClient(param.Opt[string]{}, param.Opt[string]{}))
		params, opts, err := m.prepareRequest(
			t.Context(),
			param.Opt[string]{},
			InputString("input"),
			modelsettings.ModelSettings{
				CustomizeResponsesRequest: func(ctx context.Context, params *responses.ResponseNewParams, opts []option.RequestOption) (*responses.ResponseNewParams, []option.RequestOption, error) {
					assert.Equal(t, &responses.ResponseNewParams{
						Input: responses.ResponseNewParamsInputUnion{
							OfInputItemList: responses.ResponseInputParam{{
								OfMessage: &responses.EasyInputMessageParam{
									Content: responses.EasyInputMessageContentUnionParam{
										OfString: param.NewOpt("input"),
									},
									Role: responses.EasyInputMessageRoleUser,
									Type: responses.EasyInputMessageTypeMessage,
								},
							}},
						},
						Model: "model-name",
					}, params)
					assert.Nil(t, opts)
					return customParams, customOpts, nil
				},
			},
			nil,
			nil,
			nil,
			"",
			false,
			responses.ResponsePromptParam{},
		)
		require.NoError(t, err)
		assert.Same(t, customParams, params)
		assert.Equal(t, customOpts, opts)
	})

	t.Run("with ModelSettings.CustomizeResponsesRequest returning error", func(t *testing.T) {
		customError := errors.New("error")
		m := NewOpenAIResponsesModel("model-name", NewOpenaiClient(param.Opt[string]{}, param.Opt[string]{}))
		_, _, err := m.prepareRequest(
			t.Context(),
			param.Opt[string]{},
			InputString("input"),
			modelsettings.ModelSettings{
				CustomizeResponsesRequest: func(ctx context.Context, params *responses.ResponseNewParams, opts []option.RequestOption) (*responses.ResponseNewParams, []option.RequestOption, error) {
					return nil, nil, customError
				},
			},
			nil,
			nil,
			nil,
			"",
			false,
			responses.ResponsePromptParam{},
		)
		require.ErrorIs(t, err, customError)
	})
}
