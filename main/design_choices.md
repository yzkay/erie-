the below is the spec for the CLI system

the main command is

--bench for bench marking (later)
--list shows all of the models
--stats for the current stats (later)


--mp represent the model path
--mp also works as a once in a while param, and setting --mp will keep the model
additionally -b for bin (optional, changes nothing until gguf is added)

where checkpoint is the directory ./main/io/<model_name>
help is a optional param 
run lmt --help and a help ui should appear

there is 2 kind of optional parameter 
--config is for configuring the parameter of the model
-t <float> changes the temperature of the model default is 1.0
-p <float> p value for sampling, default is 0.9
-s <int>   sets a random seed, default is 7777
-n <int>   is the number of steps to run for, default is 256, 0 = max_seq_len

--in <string> this is the start of the input prompt 
-z <string> custom path to the tokenizer
-m <int> 0 is for generating while 1 is for chat
-y <string> system prompt, only for chat
instead if you want a normal chatting format, use --chat follows by your string

--peek <int> (later) only works if --in or --chat is turned on, 
and peeks in the model top nth choice for the word (default is 5)


examples:
lmt --mp -b "model.bin"
lmt --mp -b "model.bin" --config -t 0.5 -p 0.8 -s 42
lmt --in "Hi my name is john" -z "other.bin" -m 0
lmt --chat "Hi my name is john" --peek 5 
lmt --stats 
lmt --bench 
