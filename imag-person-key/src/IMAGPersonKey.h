#pragma once
#include <FFGLSDK.h>
#include <string>
#include <vector>
#include "MattingEngine.h"

class IMAGPersonKey : public CFFGLPlugin
{
public:
	IMAGPersonKey();
	~IMAGPersonKey() override;

	FFResult InitGL( const FFGLViewportStruct* vp ) override;
	FFResult ProcessOpenGL( ProcessOpenGLStruct* pGL ) override;
	FFResult DeInitGL() override;

	FFResult SetFloatParameter( unsigned int index, float value ) override;
	float GetFloatParameter( unsigned int index ) override;

private:
	void PushParamsToEngine();
	void Readback( const FFGLTextureStruct& input );
	void UploadMaskIfNew();
	bool EnsureDownFBO( int w, int h );
	void ReleasePBOs();

	ffglex::FFGLShader downShader;
	ffglex::FFGLShader compShader;
	ffglex::FFGLScreenQuad quad;
	ffglex::FFGLFBO downFBO;
	int downW = 0, downH = 0;

	static const int kNumPBO = 3;
	GLuint pbo[ kNumPBO ]     = { 0, 0, 0 };
	GLsync fence[ kNumPBO ]   = { nullptr, nullptr, nullptr };
	int pboW[ kNumPBO ]       = { 0, 0, 0 };
	int pboH[ kNumPBO ]       = { 0, 0, 0 };
	float pboRatio[ kNumPBO ] = { 0, 0, 0 };
	int pboWrite              = 0;

	GLuint maskTex = 0;
	int maskW = 0, maskH = 0;
	bool haveMask = false;
	std::vector< uint8_t > maskBuf;

	ipk::MattingEngine engine;
	bool engineStarted = false;

	// parameter values, in the ranges declared in the constructor
	float output     = 0.0f; // option
	float model      = 0.0f; // option
	float resolution = 1.0f; // option
	float threshold  = 0.5f;
	float softness   = 1.0f;
	float grow       = 0.0f; // px, -10..10
	float stability  = 0.0f; // 0..0.9
	float people     = 0.0f; // option
	float minSize    = 0.5f; // % of frame, 0..10
	float cropL = 0.0f, cropR = 0.0f, cropT = 0.0f, cropB = 0.0f;
	float feather    = 0.03f;
	float invert     = 0.0f;
	float lowLatency = 1.0f;
};
