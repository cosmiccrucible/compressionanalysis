// complens_loader.js - load a CompLens *.node.json into a CompLensComp node.
//
// Usage (in the interface script, after the network exists):
//
//   include("complens_loader.js");
//
//   const var nodeFile = FileSystem.getFolder(FileSystem.Documents).getChildFile("bus_auto.node.json");
//   CompLens.loadModel("CompLensFX", 0, nodeFile, {"network": "CompLensNet", "node": "CompLensComp1"});
//
// Arguments
//   processorId    id of the Script FX module that hosts the network
//   sliderPackIndex index of the external SliderPack slot the node's model
//                   slot is connected to (Slot #1 in the node editor = 0; see README)
//   source         a File object (the .node.json), an already parsed object, or a
//                  string path (absolute, or relative to the UserPresets folder)
//   options        {"network": <exact id of the DSP network>, "node": <node id>}
//                  needed to set the node parameters; without it only the model
//                  data is loaded and the knobs keep their current values, which
//                  override the model defaults (e.g. SC HPF 20 Hz removes the
//                  model's sidechain HPF). Always pass options.
//                  Hardcoded / exported network (node not reachable from script):
//                  {"rootParameters": true} or {"rootParameters": {"Threshold": 1, ...}}
//                  sets the network root parameters through the effect's
//                  setAttribute; call from onInit (Synth.getEffect).
//
// Order does not matter: the node re-applies the last value of every parameter
// that was set whenever it decodes a new model, so the model can be loaded before
// or after the parameters.
//
// The node parameter names are the keys of "parameters" in the .node.json.
// Bypass is not part of the file and is never set here.

namespace CompLens
{
	const var FORMAT = "complens-node";
	// Version 1 = 335 floats, version 2 = 337 floats (adds the release extension block).
	const var VERSION_1 = 1;
	const var VERSION_2 = 2;
	const var MODEL_LENGTH_V1 = 335;
	const var MODEL_LENGTH_V2 = 337;

	// Same names and order as the node (complens/node_format.py NODE_PARAMETERS).
	const var PARAMETER_NAMES = ["Input", "Threshold", "Ratio", "Knee", "Attack", "Release",
	                             "Makeup", "Mix", "Stereo Link", "SC Source", "SC HPF", "SC LPF"];

	// Turns a File object, a parsed object or a path string into the parsed object.
	function parseSource(source)
	{
		if (typeof source == "string")
			return Engine.loadFromJSON(source);

		// A parsed .node.json has a "format" property. A File object has not
		// (reading an unknown property gives undefined), so it is a File.
		if (isDefined(source.format))
			return source;

		return source.loadAsObject();
	}

	// The node's SC Source parameter is 0 = Input, 1 = External. The file stores the
	// core enum 0 = input, 1 = output, 2 = external.
	function mapParameter(name, value)
	{
		if (name == "SC Source")
		{
			if (value == 2)
				return 1;

			return 0;
		}

		return value;
	}

	// Root-parameter path (hardcoded / exported networks, where the node itself cannot
	// be reached from script): the network has one root parameter per node parameter
	// and the effect's setAttribute drives them. options.rootParameters is
	//   true      look the index up by parameter name (effect.getAttributeIndex(name)),
	//             so the root parameters must be named exactly like the node parameters
	//   an object {"Threshold": 0, "Ratio": 1, ...}  name -> root parameter index
	// Synth.getEffect() only works in onInit, so call loadModel from onInit.
	function setRootParameters(processorId, rootParameters, parameters)
	{
		var fx = Synth.getEffect(processorId);

		if (!isDefined(fx))
		{
			Console.print("CompLens: effect " + processorId + " not found");
			return false;
		}

		var ok = true;

		for (var i = 0; i < PARAMETER_NAMES.length; i++)
		{
			var name = PARAMETER_NAMES[i];

			if (!isDefined(parameters[name]))
				continue;

			var index = -1;

			if (rootParameters == true)
				index = fx.getAttributeIndex(name);
			else if (isDefined(rootParameters[name]))
				index = rootParameters[name];

			if (index < 0)
			{
				Console.print("CompLens: no root parameter for " + name);
				ok = false;
				continue;
			}

			fx.setAttribute(index, mapParameter(name, parameters[name]));
		}

		return ok;
	}

	// Sets every parameter found in the "parameters" object on the node.
	function setNodeParameters(processorId, options, parameters)
	{
		if (!isDefined(options))
		{
			Console.print("CompLens: no options given, node parameters NOT set. The knobs keep their " +
			              "current values (HISE initialises every node parameter), which override the model defaults.");
			return false;
		}

		if (isDefined(options.rootParameters) && options.rootParameters != false)
			return setRootParameters(processorId, options.rootParameters, parameters);

		if (!isDefined(options.network) || !isDefined(options.node))
		{
			Console.print("CompLens: options.network / options.node missing, node parameters not set");
			return false;
		}

		// Engine.getDspNetworkReference raises a script error when the processor exists but
		// the network id does not, and no script API lists network ids: options.network must
		// be the exact network id. It returns undefined only if the processor is not found.
		var network = Engine.getDspNetworkReference(processorId, options.network);

		if (!isDefined(network))
		{
			Console.print("CompLens: network " + options.network + " not found in " + processorId);
			return false;
		}

		var node = network.get(options.node);

		if (!isDefined(node))
		{
			Console.print("CompLens: node " + options.node + " not found in network " + options.network);
			return false;
		}

		var ok = true;

		for (var i = 0; i < PARAMETER_NAMES.length; i++)
		{
			var name = PARAMETER_NAMES[i];

			if (!isDefined(parameters[name]))
				continue;

			var p = node.getParameter(name);

			if (!isDefined(p))
			{
				Console.print("CompLens: node has no parameter " + name);
				ok = false;
				continue;
			}

			p.setValue(mapParameter(name, parameters[name]));
		}

		return ok;
	}

	// Loads the model data and sets the node parameters. Returns true on success.
	function loadModel(processorId, sliderPackIndex, source, options)
	{
		if (!isDefined(source))
		{
			Console.print("CompLens: no source given (file not found?)");
			return false;
		}

		var doc = parseSource(source);

		if (!isDefined(doc) || !isDefined(doc.format))
		{
			Console.print("CompLens: could not read the node file");
			return false;
		}

		if (doc.format != FORMAT)
		{
			Console.print("CompLens: wrong format " + doc.format + " (expected " + FORMAT + ")");
			return false;
		}

		if (doc.version != VERSION_1 && doc.version != VERSION_2)
		{
			Console.print("CompLens: unsupported version " + doc.version + " (expected " + VERSION_1 + " or " + VERSION_2 + ")");
			return false;
		}

		var data = doc.data;
		var expectedLength = doc.version == VERSION_2 ? MODEL_LENGTH_V2 : MODEL_LENGTH_V1;

		if (!isDefined(data) || data.length != expectedLength)
		{
			Console.print("CompLens: the data array of a version " + doc.version + " file must have " +
			              expectedLength + " values");
			return false;
		}

		var pack = Engine.getComplexDataReference("SliderPack", processorId, sliderPackIndex);

		if (!isDefined(pack))
		{
			Console.print("CompLens: no SliderPack at slot index " + sliderPackIndex + " of " + processorId);
			return false;
		}

		// SliderPackData copies min(data.length, numSliders) values, so resize first.
		if (pack.getNumSliders() != data.length)
			pack.setNumSliders(data.length);

		pack.setAllValues(data);

		if (isDefined(doc.parameters))
			return setNodeParameters(processorId, options, doc.parameters);

		return true;
	}

	// Same as loadModel, with the .node.json content as a string.
	function loadModelFromString(processorId, sliderPackIndex, jsonString, options)
	{
		return loadModel(processorId, sliderPackIndex, JSON.parse(jsonString), options);
	}
}
