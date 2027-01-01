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

package agents_test

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/nlpodyssey/openai-agents-go/agents"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestToOpenaiWithNewFunctionToolIncludesDescriptionKey(t *testing.T) {
	type weatherArgs struct {
		City string `json:"city"`
	}
	handler := func(_ context.Context, args weatherArgs) (string, error) {
		return args.City, nil
	}

	for _, tc := range []struct {
		name        string
		description string
	}{
		{name: "non-empty description", description: "gets the current weather in a city"},
		{name: "empty description", description: ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tool := agents.NewFunctionTool("get_weather", tc.description, handler)
			assert.Equal(t, tc.description, tool.Description)

			converted, err := agents.ChatCmplConverter().ToolToOpenai(tool)
			require.NoError(t, err)
			require.NotNil(t, converted)

			raw, err := json.Marshal(converted)
			require.NoError(t, err)

			var payload map[string]any
			require.NoError(t, json.Unmarshal(raw, &payload))

			fnObj, ok := payload["function"].(map[string]any)
			require.True(t, ok)

			descVal, hasDesc := fnObj["description"]
			require.True(t, hasDesc, "serialized function tool JSON must always include 'description' key: %s", string(raw))
			assert.Equal(t, tc.description, descVal)
		})
	}
}

func TestToOpenaiWithFunctionTool(t *testing.T) {
	tool := agents.FunctionTool{
		Name:        "some_function",
		Description: "Function description.",
		ParamsJSONSchema: map[string]any{
			"title":                "some_function_args",
			"type":                 "object",
			"required":             []string{"a"},
			"additionalProperties": false,
			"properties": map[string]any{
				"a": map[string]any{"title": "A", "type": "string"},
			},
		},
		OnInvokeTool: func(context.Context, string) (any, error) {
			return nil, nil
		},
	}

	result, err := agents.ChatCmplConverter().ToolToOpenai(tool)
	require.NoError(t, err)
	assert.Equal(t, openai.ChatCompletionFunctionTool(
		openai.FunctionDefinitionParam{
			Name:        "some_function",
			Strict:      param.Opt[bool]{},
			Description: param.NewOpt("Function description."),
			Parameters:  tool.ParamsJSONSchema,
		},
	), *result)
}

func TestConvertHandoffTool(t *testing.T) {
	agent := &agents.Agent{
		Name:               "test_1",
		HandoffDescription: "test_2",
	}
	handoff, err := agents.SafeHandoffFromAgent(agents.HandoffFromAgentParams{
		Agent: agent,
	})
	require.NoError(t, err)
	require.NotNil(t, handoff)

	result := agents.ChatCmplConverter().ConvertHandoffTool(*handoff)

	assert.Equal(t, openai.ChatCompletionFunctionTool(
		openai.FunctionDefinitionParam{
			Name:        agents.DefaultHandoffToolName(agent),
			Strict:      param.Opt[bool]{},
			Description: param.NewOpt(agents.DefaultHandoffToolDescription(agent)),
			Parameters:  handoff.InputJSONSchema,
		},
	), result)
}

func TestToolConverterHostedToolsErrors(t *testing.T) {
	tools := []agents.Tool{
		agents.CodeInterpreterTool{},
		agents.ComputerTool{},
		agents.FileSearchTool{},
		agents.ImageGenerationTool{},
		agents.LocalShellTool{},
		agents.WebSearchTool{},
	}

	for _, tool := range tools {
		t.Run(tool.ToolName(), func(t *testing.T) {
			_, err := agents.ChatCmplConverter().ToolToOpenai(tool)
			assert.ErrorAs(t, err, &agents.UserError{})
		})
	}
}
